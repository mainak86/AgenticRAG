import os
from typing import TypedDict, Annotated, Sequence, Literal
from operator import add

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langgraph.graph import StateGraph, END

class AgentState(TypedDict):
    """State of the RAG agent"""
    messages: Annotated[Sequence[BaseMessage], add]
    query: str
    retrieved_docs: list
    final_answer: str
    
    # Decision tracking fields
    answer_evaluation: str  # Result of meta prompt evaluation
    decision: str           # Decision: approve/regenerate/refine
    iteration_count: int    # Track regeneration attempts

class LanggraphRAGAgent:
    def __init__(
        self,
        azure_endpoint: str,
        azure_api_key: str,
        azure_deployment: str,
        azure_api_version: str = "2024-12-01-preview",
        azure_embedding_deployment: str = None,
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_documents",
        meta_prompt: str = None,
        max_iterations: int = 3
    ):
        """
        Initialize the LangGraph RAG Agent
        
        Args:
            azure_endpoint: Azure OpenAI endpoint URL
            azure_api_key: Azure OpenAI API key
            azure_deployment: Azure OpenAI deployment name for GPT-4
            azure_api_version: Azure OpenAI API version
            azure_embedding_deployment: Azure OpenAI embedding deployment name
            persist_directory: ChromaDB persistence directory
            collection_name: ChromaDB collection name
            meta_prompt: Meta prompt for answer evaluation (from config)
            max_iterations: Maximum regeneration attempts
        """
        self.llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            azure_deployment=azure_deployment,
            api_version=azure_api_version,
            temperature=0.7,
            max_tokens=1000
        )

        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            azure_deployment=azure_embedding_deployment or "text-embedding-3-large",
            api_version=azure_api_version
        )

        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )

        self.meta_prompt = meta_prompt or self._default_meta_prompt()
        self.max_iterations = max_iterations
        self.graph = self._create_graph()
        

    def _default_meta_prompt(self) -> str:
        """Default meta prompt for answer evaluation"""
        return """You are an answer quality evaluator. Evaluate the following answer based on these criteria:

1. Relevance - Does it directly answer the question?
2. Accuracy - Is the information correct based on the context?
3. Completeness - Does it cover all important aspects?
4. Clarity - Is it clear and well-structured?

Question: {query}
Answer: {answer}
Context Documents: {num_docs} documents used

Based on your evaluation, respond with ONE of the following:
- "approve" - Answer is good, no changes needed
- "regenerate" - Answer needs to be completely regenerated
- "refine" - Answer is good but needs minor improvements

Respond with ONLY the decision word (approve/regenerate/refine) followed by a brief reason."""
    
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow with conditional decision node"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("retrieve", self._retrieve_documents)
        workflow.add_node("generate", self._generate_answer)
        workflow.add_node("evaluate", self._evaluate_answer)  # NEW: Decision node
        workflow.add_node("refine", self._refine_answer)      # NEW: Refinement node
        
        # Define the flow
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "evaluate")  # NEW: Go to evaluation
        
        # NEW: Conditional edges from evaluate node
        workflow.add_conditional_edges(
            "evaluate",
            self._route_after_evaluation,
            {
                "approve": END,           # Answer is good - done!
                "regenerate": "generate", # Regenerate from scratch
                "refine": "refine",       # Minor refinements
                "max_iterations": END     # Hit iteration limit
            }
        )
        
        # After refinement, evaluate again
        workflow.add_edge("refine", "evaluate")
        
        # Compile the graph
        return workflow.compile()
    

    def _retrieve_documents(self, state: AgentState) -> AgentState:
        """
        Retrieve relevant documents from ChromaDB
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with retrieved documents
        """
        query = state["query"]
        
        # Retrieve relevant documents
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        docs = retriever.invoke(query)
        
        return {
            **state,
            "retrieved_docs": docs,
            "iteration_count": state.get("iteration_count", 0)
        }
    
    def _generate_answer(self, state: AgentState) -> AgentState:
        """
        Generate answer using retrieved documents and GPT-4
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with final answer
        """
        query = state["query"]
        docs = state["retrieved_docs"]
        iteration = state.get("iteration_count", 0)

        context = "\n\n".join([
            f"Document {i+1} (Source: {doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}"
            for i, doc in enumerate(docs)
        ])

        system_prompt = """You are a helpful AI assistant that answers questions based on the provided context.
        Use the following context to answer the user's question. If you cannot answer the question based on the context, say so.

        Context:
        {context}
        """
        # If this is a regeneration, add instruction to try a different approach
        if iteration > 0:
            system_prompt += "\n\nNote: This is a regeneration attempt. Please provide a different perspective or more detailed answer."
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", "{query}")
        ])
        
        # Generate response
        chain = prompt | self.llm
        response = chain.invoke({
            "context": context,
            "query": query
        })

        answer = response.content

        # Update messages
        messages = list(state.get("messages", []))
        messages.append(HumanMessage(content=query))
        messages.append(AIMessage(content=answer))

        return {
            **state,
            "messages": messages,
            "final_answer": answer
        }
    
    # ========================================================================
    # NEW: Evaluation Node
    # ========================================================================
    
    def _evaluate_answer(self, state: AgentState) -> AgentState:
        """
        Evaluate the generated answer using the meta prompt
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with evaluation and decision
        """
        query = state["query"]
        answer = state["final_answer"]
        docs = state["retrieved_docs"]
        
        
        # Format the meta prompt with actual values
        evaluation_prompt = self.meta_prompt.format(
            query=query,
            answer=answer,
            num_docs=len(docs)
        )
        
        # Use LLM to evaluate
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an objective answer evaluator."),
            ("user", evaluation_prompt)
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({})
        
        evaluation_result = response.content.strip().lower()
        
        # Extract decision (first word should be approve/regenerate/refine)
        decision = evaluation_result.split()[0] if evaluation_result else "approve"
        
        # Validate decision
        if decision not in ["approve", "regenerate", "refine"]:
            decision = "approve"  # Default to approve if unclear
        
        
        return {
            **state,
            "answer_evaluation": evaluation_result,
            "decision": decision
        }
    
    # ========================================================================
    # NEW: Decision Router
    # ========================================================================
    
    def _route_after_evaluation(self, state: AgentState) -> str:
        """
        Route based on evaluation decision
        
        Args:
            state: Current agent state
            
        Returns:
            Next node name
        """
        decision = state.get("decision", "approve")
        iteration = state.get("iteration_count", 0)
        
        # Check if we've hit max iterations
        if iteration >= self.max_iterations:
            return "max_iterations"
        
        # Route based on decision
        if decision == "approve":
            return "approve"
        elif decision == "regenerate":
            return "regenerate"
        elif decision == "refine":
            return "refine"
        else:
            # Default to approve
            return "approve"
    
    # ========================================================================
    # NEW: Refinement Node
    # ========================================================================
    
    def _refine_answer(self, state: AgentState) -> AgentState:
        """
        Refine the existing answer with minor improvements
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with refined answer
        """
        query = state["query"]
        original_answer = state["final_answer"]
        evaluation = state.get("answer_evaluation", "")
        docs = state["retrieved_docs"]
        
        # Prepare context
        context = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}"
            for i, doc in enumerate(docs)
        ])
        
        # Create refinement prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an answer refinement specialist. 
Improve the following answer based on the evaluation feedback while keeping the core content intact.
Make only the necessary improvements mentioned in the feedback.

Original Question: {query}

Original Answer:
{original_answer}

Evaluation Feedback:
{evaluation}

Context Documents:
{context}

Provide the refined answer:"""),
            ("user", "Please provide the refined answer.")
        ])
        
        # Generate refined answer
        chain = prompt | self.llm
        response = chain.invoke({
            "query": query,
            "original_answer": original_answer,
            "evaluation": evaluation,
            "context": context
        })
        
        refined_answer = response.content
        
        # Update messages
        messages = list(state.get("messages", []))
        messages.append(AIMessage(content=f"[Refined]: {refined_answer}"))
        
        return {
            **state,
            "messages": messages,
            "final_answer": refined_answer,
            "iteration_count": state.get("iteration_count", 0) + 1
        }
    
    # ========================================================================
    # Helper Methods
    # ========================================================================
    
    def ingest_pdf(
        self,
        pdf_path: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> int:
        """
        Ingest a PDF document into ChromaDB
        
        Args:
            pdf_path: Path to PDF file
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            
        Returns:
            Number of chunks added
        """
        
        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        
        # Add to vector store
        self.vectorstore.add_documents(chunks)
        
        return len(chunks)
    
    def query(self, question: str) -> dict:
        """
        Query the RAG agent with evaluation
        
        Args:
            question: User question
            
        Returns:
            Dictionary with answer, evaluation, and retrieved documents
        """
        
        # Initialize state
        initial_state = {
            "messages": [],
            "query": question,
            "retrieved_docs": [],
            "final_answer": "",
            "answer_evaluation": "",
            "decision": "",
            "iteration_count": 0
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)
        
        return {
            "answer": final_state["final_answer"],
            "retrieved_docs": final_state["retrieved_docs"],
            "messages": final_state["messages"],
            "evaluation": final_state.get("answer_evaluation", ""),
            "decision": final_state.get("decision", ""),
            "iterations": final_state.get("iteration_count", 0)
        }
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the ChromaDB collection"""
        collection = self.vectorstore._collection
        count = collection.count()
        
        return {
            "total_documents": count,
            "collection_name": collection.name
        }

