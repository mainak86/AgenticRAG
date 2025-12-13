"""
Test script for Agentic RAG with LangGraph
Tests the complete flow including decision nodes and conditional routing
"""

import os
import sys
from dotenv import load_dotenv
from pathlib import Path

# Import the agent

try:
    from rag_agent_with_decision import LanggraphRAGAgent
except ImportError:
    print("❌ Error: Could not import LanggraphRAGAgent")
    print("Make sure 'langgraph_rag_agent.py' is in the same directory")
    sys.exit(1)


def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def print_section(title):
    """Print a formatted section"""
    print("\n" + "-"*80)
    print(f"  {title}")
    print("-"*80)


def test_1_initialization():
    """Test 1: Initialize the agent and check configuration"""
    print_header("TEST 1: Agent Initialization")
    
    load_dotenv()
    
    # Check environment variables
    required_vars = [
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_DEPLOYMENT_NAME",
        "AZURE_EMBEDDING_DEPLOYMENT"
    ]
    
    print("\n📋 Checking environment variables...")
    missing_vars = []
    for var in required_vars:
        value = os.getenv(var)
        if value:
            print(f"  ✓ {var}: {'*' * 10} (set)")
        else:
            print(f"  ❌ {var}: Not set")
            missing_vars.append(var)
    
    if missing_vars:
        print(f"\n❌ Missing required environment variables: {', '.join(missing_vars)}")
        print("Please set them in your .env file")
        return None
    
    # Initialize agent
    print("\n🔧 Initializing LangGraph RAG Agent...")
    
    try:
        agent = LanggraphRAGAgent(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            azure_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME"),
            azure_embedding_deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT"),
            persist_directory="./test_chroma_db",
            collection_name="test_documents",
            meta_prompt=os.getenv("META_PROMPT"),
            max_iterations=3
        )
        
        print("\n✅ Agent initialized successfully!")
        
        # Get collection stats
        stats = agent.get_collection_stats()
        print(f"\n📊 Collection Statistics:")
        print(f"  - Collection Name: {stats['collection_name']}")
        print(f"  - Total Documents: {stats['total_documents']}")
        
        return agent
        
    except Exception as e:
        print(f"\n❌ Error initializing agent: {str(e)}")
        return None


def test_2_pdf_ingestion(agent):
    """Test 2: Ingest a PDF document"""
    print_header("TEST 2: PDF Ingestion")
    
    if agent is None:
        print("❌ Agent not initialized. Skipping test.")
        return False
    
    # Check for existing documents
    stats = agent.get_collection_stats()
    if stats['total_documents'] > 0:
        print(f"\n📚 Collection already has {stats['total_documents']} documents")
        use_existing = input("Use existing documents? (y/n): ").strip().lower()
        if use_existing == 'y':
            return True
    
    # Get PDF path from user
    pdf_path = input("\n📄 Enter path to PDF file (or press Enter to skip): ").strip()
    
    if not pdf_path:
        print("⚠️  Skipping PDF ingestion")
        if stats['total_documents'] == 0:
            print("❌ No documents in collection. Cannot proceed with queries.")
            return False
        return True
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"❌ File not found: {pdf_path}")
        return False
    
    # Ingest PDF
    print(f"\n🔄 Ingesting PDF: {pdf_path}")
    try:
        num_chunks = agent.ingest_pdf(
            pdf_path=pdf_path,
            chunk_size=1000,
            chunk_overlap=200
        )
        
        print(f"\n✅ Successfully ingested {num_chunks} chunks")
        
        # Show updated stats
        stats = agent.get_collection_stats()
        print(f"\n📊 Updated Collection Statistics:")
        print(f"  - Total Documents: {stats['total_documents']}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error ingesting PDF: {str(e)}")
        return False


def test_3_basic_query(agent):
    """Test 3: Basic query with decision node"""
    print_header("TEST 3: Basic Query with Decision Node")
    
    if agent is None:
        print("❌ Agent not initialized. Skipping test.")
        return
    
    stats = agent.get_collection_stats()
    if stats['total_documents'] == 0:
        print("❌ No documents in collection. Cannot run query.")
        return
    
    # Get question from user
    default_question = "What is the main topic of this document?"
    question = input(f"\n💬 Enter your question (or press Enter for default):\n   Default: '{default_question}'\n   Your question: ").strip()
    
    if not question:
        question = default_question
    
    print(f"\n🔄 Processing query: {question}")
    print("=" * 80)
    
    try:
        # Run query
        result = agent.query(question)
        
        # Display results
        print_section("QUERY RESULTS")
        
        print(f"\n💬 Question:")
        print(f"   {question}")
        
        print(f"\n📝 Final Answer:")
        print("-" * 80)
        print(result['answer'])
        print("-" * 80)
        
        print(f"\n⚖️  Evaluation Result:")
        print(f"   {result['evaluation']}")
        
        print(f"\n✓ Decision: {result['decision']}")
        print(f"🔄 Iterations: {result['iterations']}")
        print(f"📚 Documents Retrieved: {len(result['retrieved_docs'])}")
        
        if result['iterations'] > 1:
            print(f"\n⚠️  Note: Answer went through {result['iterations']} iterations")
            print(f"   (regenerated or refined {result['iterations'] - 1} times)")
        
        # Show document sources
        if result['retrieved_docs']:
            print(f"\n📂 Document Sources:")
            for i, doc in enumerate(result['retrieved_docs'][:3], 1):
                source = doc.metadata.get('source', 'Unknown')
                preview = doc.page_content[:100].replace('\n', ' ')
                print(f"   {i}. {source}")
                print(f"      Preview: {preview}...")
        
        print("\n✅ Query completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error processing query: {str(e)}")
        import traceback
        traceback.print_exc()


def test_4_multiple_queries(agent):
    """Test 4: Multiple queries to test decision patterns"""
    print_header("TEST 4: Multiple Queries - Decision Pattern Analysis")
    
    if agent is None:
        print("❌ Agent not initialized. Skipping test.")
        return
    
    stats = agent.get_collection_stats()
    if stats['total_documents'] == 0:
        print("❌ No documents in collection. Cannot run queries.")
        return
    
    # Test questions
    test_questions = [
        "What is this document about?",
        "Summarize the key points in detail",
        "What are the most important findings?"
    ]
    
    print("\n📝 Test Questions:")
    for i, q in enumerate(test_questions, 1):
        print(f"   {i}. {q}")
    
    proceed = input("\nRun all test queries? (y/n): ").strip().lower()
    if proceed != 'y':
        print("⚠️  Skipping multiple query test")
        return
    
    results = []
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*80}")
        print(f"Query {i}/{len(test_questions)}: {question}")
        print(f"{'='*80}")
        
        try:
            result = agent.query(question)
            results.append({
                'question': question,
                'decision': result['decision'],
                'iterations': result['iterations'],
                'answer_length': len(result['answer'])
            })
            
            print(f"\n✓ Decision: {result['decision']}")
            print(f"🔄 Iterations: {result['iterations']}")
            print(f"📏 Answer Length: {len(result['answer'])} characters")
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            results.append({
                'question': question,
                'decision': 'error',
                'iterations': 0,
                'answer_length': 0
            })
    
    # Analysis
    print_section("DECISION PATTERN ANALYSIS")
    
    total_queries = len(results)
    total_iterations = sum(r['iterations'] for r in results)
    avg_iterations = total_iterations / total_queries if total_queries > 0 else 0
    
    approved_first = sum(1 for r in results if r['iterations'] == 1 and r['decision'] == 'approve')
    regenerated = sum(1 for r in results if r['iterations'] > 1)
    
    print(f"\n📊 Statistics:")
    print(f"   Total Queries: {total_queries}")
    print(f"   Average Iterations: {avg_iterations:.2f}")
    print(f"   Approved on First Try: {approved_first}/{total_queries} ({approved_first/total_queries*100:.1f}%)")
    print(f"   Required Regeneration/Refinement: {regenerated}/{total_queries} ({regenerated/total_queries*100:.1f}%)")
    
    print(f"\n📋 Detailed Results:")
    for i, r in enumerate(results, 1):
        print(f"\n   Query {i}: {r['question'][:50]}...")
        print(f"      Decision: {r['decision']}")
        print(f"      Iterations: {r['iterations']}")
        print(f"      Answer Length: {r['answer_length']} chars")


def test_5_streaming_execution(agent):
    """Test 5: Stream execution to see each node"""
    print_header("TEST 5: Streaming Execution (Node-by-Node)")
    
    if agent is None:
        print("❌ Agent not initialized. Skipping test.")
        return
    
    stats = agent.get_collection_stats()
    if stats['total_documents'] == 0:
        print("❌ No documents in collection. Cannot run query.")
        return
    
    question = input("\n💬 Enter question for streaming execution: ").strip()
    if not question:
        question = "What is this document about?"
    
    # Create initial state
    initial_state = {
        "messages": [],
        "query": question,
        "retrieved_docs": [],
        "final_answer": "",
        "answer_evaluation": "",
        "decision": "",
        "iteration_count": 0
    }
    
    print(f"\n🔄 Streaming execution for: {question}")
    print("=" * 80)
    
    try:
        step_num = 0
        for step in agent.graph.stream(initial_state):
            step_num += 1
            print(f"\n{'='*80}")
            print(f"📍 STEP {step_num}: {list(step.keys())[0].upper()}")
            print(f"{'='*80}")
            
            for node_name, node_state in step.items():
                
                if 'retrieved_docs' in node_state and node_state['retrieved_docs']:
                    print(f"\n✓ Retrieved Documents: {len(node_state['retrieved_docs'])}")
                    for i, doc in enumerate(node_state['retrieved_docs'][:2], 1):
                        preview = doc.page_content[:80].replace('\n', ' ')
                        print(f"   Doc {i}: {preview}...")
                
                if 'final_answer' in node_state and node_state['final_answer']:
                    answer = node_state['final_answer']
                    print(f"\n✓ Generated Answer ({len(answer)} chars):")
                    print(f"   {answer[:150]}...")
                
                if 'answer_evaluation' in node_state and node_state['answer_evaluation']:
                    print(f"\n⚖️  Evaluation:")
                    print(f"   {node_state['answer_evaluation']}")
                
                if 'decision' in node_state and node_state['decision']:
                    print(f"\n✓ Decision: {node_state['decision']}")
                
                if 'iteration_count' in node_state:
                    print(f"\n🔄 Iteration Count: {node_state['iteration_count']}")
        
        print(f"\n{'='*80}")
        print("✅ Streaming execution completed!")
        print(f"{'='*80}")
        
    except Exception as e:
        print(f"\n❌ Error in streaming execution: {str(e)}")
        import traceback
        traceback.print_exc()


def test_6_custom_meta_prompt(agent):
    """Test 6: Test with a custom meta prompt"""
    print_header("TEST 6: Custom Meta Prompt Test")
    
    print("\n📝 This test creates a new agent instance with a custom meta prompt")
    print("   The custom prompt will be more strict about quality")
    
    proceed = input("\nProceed with custom meta prompt test? (y/n): ").strip().lower()
    if proceed != 'y':
        print("⚠️  Skipping custom meta prompt test")
        return
    
    # Define custom strict meta prompt
    custom_prompt = """You are a STRICT answer quality evaluator.

Question: {query}
Answer: {answer}
Documents Used: {num_docs}

STRICT Evaluation Criteria (ALL must be perfect):
1. Directly answers the question - no tangents
2. Uses information from provided documents
3. Factually accurate and verifiable
4. Complete with no missing key information
5. Clear, concise, and well-organized
6. No hallucinations or unsupported claims

Decision Rules:
- "approve" - ONLY if ALL criteria are perfectly met
- "regenerate" - If answer is fundamentally flawed or incomplete
- "refine" - If mostly good but needs improvements

Response Format: [decision] - [specific reason in one sentence]"""
    
    print("\n📄 Custom Meta Prompt:")
    print("-" * 80)
    print(custom_prompt)
    print("-" * 80)
    
    try:
        # Create new agent with custom prompt
        print("\n🔧 Creating agent with custom meta prompt...")
        
        load_dotenv()
        custom_agent = LanggraphRAGAgent(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            azure_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME"),
            azure_embedding_deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT"),
            persist_directory="./test_chroma_db",
            collection_name="test_documents",
            meta_prompt=custom_prompt,  # Custom prompt
            max_iterations=3
        )
        
        print("✅ Custom agent created successfully!")
        
        # Test with a question
        question = input("\n💬 Enter question for strict evaluation: ").strip()
        if not question:
            question = "Explain the main concepts"
        
        print(f"\n🔄 Processing with STRICT evaluation: {question}")
        print("=" * 80)
        
        result = custom_agent.query(question)
        
        print_section("STRICT EVALUATION RESULTS")
        
        print(f"\n💬 Answer:")
        print("-" * 80)
        print(result['answer'])
        print("-" * 80)
        
        print(f"\n⚖️  Strict Evaluation:")
        print(f"   {result['evaluation']}")
        
        print(f"\n✓ Decision: {result['decision']}")
        print(f"🔄 Iterations: {result['iterations']}")
        
        if result['iterations'] > 1:
            print(f"\n⚠️  Note: Strict evaluation required {result['iterations']} iterations")
            print("   (The custom prompt is more demanding)")
        else:
            print("\n✅ Answer passed strict evaluation on first try!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


def test_7_graph_visualization():
    """Test 7: Visualize the graph structure"""
    print_header("TEST 7: Graph Structure Visualization")
    
    print("\n📊 LangGraph Workflow Structure:")
    print("\n" + "="*80)
    
    print("""
    ┌─────────────────┐
    │  START: Query   │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   1. RETRIEVE   │  ← Get relevant documents from ChromaDB
    │                 │    (Similarity search, k=4)
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   2. GENERATE   │  ← Generate answer with GPT-4
    │                 │    (Uses retrieved context)
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   3. EVALUATE   │  ← Evaluate answer quality
    │                 │    (Uses meta prompt)
    └────────┬────────┘
             │
    ┌────────┴────────┬────────────┬────────────┐
    │                 │            │            │
    ▼                 ▼            ▼            ▼
[approve]      [regenerate]   [refine]   [max_iterations]
    │                 │            │            │
    │                 │            ▼            │
    │                 │    ┌───────────────┐   │
    │                 │    │  4. REFINE    │   │
    │                 │    │  (Polish)     │   │
    │                 │    └───────┬───────┘   │
    │                 │            │            │
    │                 │            ▼            │
    │                 │      (back to          │
    │                 │       EVALUATE)         │
    │                 │                         │
    │                 └─────────►(back to      │
    │                           GENERATE)       │
    │                                           │
    ▼                                           ▼
    ┌───────────────────────────────────────────┐
    │              END: Return Answer            │
    └───────────────────────────────────────────┘
    """)
    
    print("="*80)
    
    print("\n📋 Node Descriptions:")
    print("\n1. RETRIEVE")
    print("   - Retrieves relevant documents from ChromaDB")
    print("   - Uses similarity search (k=4 documents)")
    print("   - Initializes iteration counter")
    
    print("\n2. GENERATE")
    print("   - Generates answer using GPT-4")
    print("   - Uses retrieved documents as context")
    print("   - On retry, adds note for different perspective")
    
    print("\n3. EVALUATE")
    print("   - Evaluates answer quality using meta prompt")
    print("   - Makes decision: approve/regenerate/refine")
    print("   - Considers relevance, accuracy, completeness, clarity")
    
    print("\n4. REFINE (conditional)")
    print("   - Improves existing answer based on feedback")
    print("   - Keeps core content, makes targeted improvements")
    print("   - Goes back to EVALUATE after refinement")
    
    print("\n🔀 Decision Points:")
    print("\n- approve → END (answer is good)")
    print("- regenerate → GENERATE (start over with new attempt)")
    print("- refine → REFINE (polish existing answer)")
    print("- max_iterations → END (iteration limit reached)")
    
    print("\n⚙️  Configuration:")
    print("- max_iterations: Controls maximum retry attempts (default: 3)")
    print("- meta_prompt: Configurable evaluation template (.env)")
    print("- Temperature: 0.7 (balanced creativity/consistency)")
    print("- Max tokens: 1000 per response")


def main():
    """Main test suite"""
    print("="*80)
    print("  🧪 AGENTIC RAG WITH LANGGRAPH - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    print("\nThis test suite will validate the complete workflow:")
    print("  ✓ Agent initialization")
    print("  ✓ PDF ingestion")
    print("  ✓ Query with decision node")
    print("  ✓ Multiple queries (pattern analysis)")
    print("  ✓ Streaming execution")
    print("  ✓ Custom meta prompt")
    print("  ✓ Graph visualization")
    
    # Test 1: Initialize agent
    agent = test_1_initialization()
    
    if agent is None:
        print("\n❌ Failed to initialize agent. Exiting.")
        return
    
    # Test 2: PDF ingestion
    has_docs = test_2_pdf_ingestion(agent)
    
    if not has_docs:
        print("\n❌ No documents available. Cannot proceed with query tests.")
        return
    
    # Interactive menu for remaining tests
    while True:
        print("\n" + "="*80)
        print("  📋 Test Menu")
        print("="*80)
        print("\n3. Basic Query with Decision Node")
        print("4. Multiple Queries (Decision Pattern Analysis)")
        print("5. Streaming Execution (See Node-by-Node Flow)")
        print("6. Custom Meta Prompt Test")
        print("7. Graph Structure Visualization")
        print("8. Run All Remaining Tests")
        print("9. Exit")
        
        choice = input("\nEnter your choice (3-9): ").strip()
        
        if choice == '3':
            test_3_basic_query(agent)
        elif choice == '4':
            test_4_multiple_queries(agent)
        elif choice == '5':
            test_5_streaming_execution(agent)
        elif choice == '6':
            test_6_custom_meta_prompt(agent)
        elif choice == '7':
            test_7_graph_visualization()
        elif choice == '8':
            test_3_basic_query(agent)
            test_4_multiple_queries(agent)
            test_5_streaming_execution(agent)
            test_6_custom_meta_prompt(agent)
            test_7_graph_visualization()
            print("\n✅ All tests completed!")
            break
        elif choice == '9':
            print("\n👋 Goodbye!")
            break
        else:
            print("\n❌ Invalid choice. Please enter 3-9.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()