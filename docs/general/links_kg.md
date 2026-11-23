# Knowledge Graphs
> Working collection of resources around Knowledge Graphs, GraphRAG, semantic layers,
> ontologies, graph databases, agent memory/context graphs, and graph-based AI.
---
# 1. Learning & Reference Material
## Courses and tutorials
- ⭐ [Temporal Agents with Knowledge Graphs](https://github.com/openai/openai-cookbook/blob/main/examples/partners/temporal_agents_with_knowledge_graphs/temporal_agents.ipynb)  OpenAI Cookbook, ~80 pages.
- [Knowledge Graphs for RAG - DeepLearning.AI](https://learn.deeplearning.ai/courses/knowledge-graphs-rag/lesson/1/introduction)
- [Agentic Knowledge Graph Construction - DeepLearning.AI](https://www.deeplearning.ai/short-courses/agentic-knowledge-graph-construction/)  
  ~3h training.
## Surveys and landscape
- [A Survey of Graph Retrieval-Augmented Generation for Customized Large Language Models](https://arxiv.org/pdf/2501.13958)
- [The AI-Native GraphDB + GraphRAG + Graph Memory Landscape & Market Catalog](https://dev.to/yigit-konur/the-ai-native-graphdb-graphrag-graph-memory-landscape-market-catalog-2198)
---
# 2. GraphRAG & Knowledge Graph Frameworks
# 2.1 General GraphRAG frameworks
## LangChain
- ⭐ [Build a Question Answering application over a Graph Database](https://python.langchain.com/docs/tutorials/graph/)
- [Graph integrations](https://python.langchain.com/docs/integrations/graphs/)
- [Graph Vector Stores](https://python.langchain.com/v0.2/api_reference/community/graph_vectorstores.html)
## LightRAG / RAG-Anything
- ⭐ [LightRAG - Simple and Fast Retrieval-Augmented Generation](https://github.com/HKUDS/LightRAG/tree/main)
- [Construct Knowledge Graph - RAGFlow](https://ragflow.io/docs/dev/construct_knowledge_graph)
- [LightRAG: A GraphRAG Alternative](https://medium.com/@samarrana407/lightrag-a-graphrag-alternative-636d644a05cb)
- [RAG-Anything - All-in-One RAG Framework](https://github.com/HKUDS/RAG-Anything)
## Microsoft / AWS
- [LazyGraphRAG: Setting a new standard for quality and cost - Microsoft Research](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/?utm_source=substack&utm_medium=email)
- [AWS GraphRAG Toolkit](https://github.com/awslabs/graphrag-toolkit)  
  Python toolkit for graph-enhanced GenAI applications.
## Other frameworks
- [You Don't Need GraphRAG! Build a Multi-Strategy Graph Thinking AI Agent](https://medium.com/data-science-collective/you-dont-need-graphrag-build-a-multi-strategy-graph-thinking-ai-agent-a18cd2313b9d)
- [FalkorDB GraphRAG SDK](https://github.com/FalkorDB/GraphRAG-SDK)
- [ApeRAG](https://github.com/apecloud/ApeRAG)  
  Production-oriented GraphRAG with multimodal indexing, AI agents and MCP support.
- [flexible-graphrag](https://github.com/stevereiner/flexible-graphrag)  
  LlamaIndex-based graph construction with vector, GraphRAG and full-text hybrid search.
---
# 2.2 Knowledge Graph construction
- ⭐ [kg-gen - Knowledge Graph Generation from Any Text](https://github.com/stair-lab/kg-gen/)
- [AutoSchemaKG](https://github.com/HKUST-KnowComp/AutoSchemaKG)  
  Automatic KG construction combining schema generation and conceptualization.
- [docling-graph](https://github.com/docling-project/docling-graph)  
  Transform unstructured documents into validated, queryable knowledge graphs.
- [whyhow](https://github.com/whyhow-ai/whyhow)  
  Automated knowledge graph creation SDK.
- [itext2kg](https://github.com/AuvaLab/itext2kg)  
  Incremental KG construction using LLMs.
- [Google LangExtract](https://github.com/google/langextract/tree/main)  
  Structured information extraction from unstructured text with source grounding and visualization.
- [Hyper-Extract](https://github.com/yifanfeng97/hyper-extract)  
  Extract graphs, hypergraphs and spatio-temporal structures from unstructured text.
  - [Project site](https://yifanfeng97.github.io/Hyper-Extract/latest/)
---
# 2.3 KAG / Semantic-enhanced reasoning
## OpenSPG / KAG
- ⭐ [OpenSPG KAG](https://github.com/OpenSPG/KAG)  
  Logical-form-guided reasoning and retrieval framework based on OpenSPG and LLMs.
- [Semantic-enhanced Programmable Graph](https://spg.openkg.cn/en-US)
- [KAG + Multimodal RAG + LLM Agents](https://pub.towardsai.net/kag-graph-multimodal-rag-llm-agents-powerful-ai-reasoning-b3da38d31358)
- [SPG White Paper](https://eviden-my.sharepoint.com/personal/thierry_caminel_eviden_com/Documents/AI%20Notebook%20-%20Linked%20Files/Semantic-enhanced%20Programmable%20Knowledge%20Graph%20\(SPG\)%20%20White%20paper%20v1.0.pdf)
- [Introduction to KAG - Slides](https://eviden-my.sharepoint.com/personal/thierry_caminel_eviden_com/Documents/AI%20Notebook%20-%20Linked%20Files/Introduction.to.KAG-en-tc-20241111.pdf)
- ⭐ [OpenSPG Engine](https://github.com/OpenSPG/openspg)
---
# 3. Context Graphs, Agent Memory & Agentic Knowledge
This area is increasingly important: graphs are used not only as enterprise knowledge stores,
but also as **dynamic context and memory for AI agents**.
# 3.1 Context graph platforms
- ⭐ [TrustGraph - The Context Graph Factory for AI](https://github.com/trustgraph-ai/trustgraph)  
  Build, manage and deploy AI-optimized Context Graphs.
- ⭐ [Semantica](https://github.com/semantica-agi/semantica)  
  Graph-native infrastructure for context and accountable AI systems.
# 3.2 Temporal / agent memory
- [Graphiti](https://github.com/getzep/graphiti)  
  Real-time knowledge graphs for AI agents.
- ⭐ [Neo4j Agent Memory](https://github.com/neo4j-labs/agent-memory)  
  Graph-native memory for AI agents and context graphs.
- ⭐ [Cognee](https://github.com/topoteretes/cognee)  
  Memory infrastructure for AI agents.
- [Cognee AI Memory tutorial](https://github.com/NirDiamant/agents-towards-production/blob/main/tutorials/ai-memory-with-cognee/cognee-ai-memory.ipynb)
- [Mem0](https://github.com/mem0ai/mem0)  
  Memory layer for AI applications.
# 3.3 Code knowledge graphs
- [Graphify](https://github.com/Graphify-Labs/graphify)  
  Turns code, documentation, SQL schemas, configs and PDFs into a queryable knowledge graph.
- ⭐ [GitNexus](https://github.com/abhigyanpatwari/GitNexus)  
  Browser-based code knowledge graph with integrated GraphRAG agent.
---
# 4. Ontologies & Semantic Technologies
# 4.1 Foundations
- [Semantic Web for the Working Ontologist](http://www.acad.bg/ebook/semantic/0123735564%20-%20Morgan%20Kaufmann%20-%20Semantic%20Web%20for%20the%20Working%20Ontologist%20Effective%20Modeling%20in%20RDFS%20and%20OWL%20-%20\(2008\).pdf)
- ⭐ [Open Knowledge Graphs](https://openknowledgegraphs.com/)
- [DBpedia Knowledge Graph Catalog](https://kg-catalog.dbpedia.org/index.html)
- [IndustryKG - A Semantic-Technologies View of the Global Economy](https://medium.com/@skontopo2009/industrykg-deep-dive-a-semantic-technologies-view-of-the-global-economy-9bbc07fbec85)
# 4.2 RDF / Ontology tooling
- [rudof](https://github.com/rudof-project/rudof)  
  RDF data-shapes implementation in Rust.
- [Neo4j Ontology Graph Specification](https://neo4j.com/docs/ontology-graph-spec/)
# 4.3 Ontology and semantic context for AI
- ⭐ [AWS Context Ontology Accelerator](https://github.com/aws/context-ontology-accelerator)  
  Open-source ontology-based semantic context accelerator for more accurate,
  consistent and explainable AI-agent decisions.
- [NVIDIA Auto Ontology: Text-to-SQL, MCP & Semantic Layers](https://medium.com/@adnanmasood/nvidia-auto-ontology-text-to-sql-mcp-b5dfc3e5efc0)
---
# 5. Semantic Layers & Interoperability
Semantic layers increasingly overlap with ontologies as AI systems require explicit,
governed business meaning rather than only physical schemas.
# 5.1 Microsoft
- ⭐ [Fabric IQ: The Semantic Foundation for Enterprise AI](https://blog.fabric.microsoft.com/en-us/blog/introducing-fabric-iq-the-semantic-foundation-for-enterprise-ai?ft=All)
# 5.2 Open semantic interoperability
- [Apache Ossie](https://ossie.apache.org/)  
  Industry-wide effort for exchanging semantic metadata across analytics, AI and BI platforms.
- [Apache Ossie GitHub](https://github.com/apache/ossie)
- [Snowflake - Open Semantic Interchange Initiative](https://www.snowflake.com/en/blog/open-semantic-interchange-ai-standard/)
---
# 6. Commercial / Cloud Knowledge Graph Platforms
- [Google Cloud Enterprise Knowledge Graph](https://cloud.google.com/enterprise-knowledge-graph/docs)
- **Google Spanner Graph + Agentspace**
- **Microsoft Fabric IQ + Cosmos DB / OmniRAG**
- [Siemens RapidMiner Graph Studio](https://www.siemens.com/en-us/products/rapidminer/graph-studio/)
---
# 7. Graph Databases & Graph Engines
# 7.1 Landscape
- [GDB-Engines - Graph Database Comparison](https://gdb-engines.com/)
# 7.2 Major / established
- **Neo4j**
- [Apache AGE](https://github.com/apache/age)  
  Graph extension for PostgreSQL.
- [SurrealDB](https://github.com/surrealdb/surrealdb)  
  Distributed document/graph database.
- [FalkorDB](https://github.com/FalkorDB/FalkorDB)  
  Graph database using GraphBLAS sparse-matrix representation.
- [ArcadeDB](https://github.com/ArcadeData/arcadedb)  
  Multi-model database supporting SQL, Cypher and Gremlin.
# 7.3 Embedded / lightweight / emerging
- [Kuzu](https://kuzudb.com/)  
  Embeddable, scalable graph database.
  - [Kuzu Vector Search](https://docs.kuzudb.com/extensions/vector/)
- ⭐ [LadybugDB](https://ladybugdb.com/)  
  Graph database for object storage.
  - [Agentic memory implementation](https://github.com/Volland/agentic-memory)
  - [Memory Ontology](https://github.com/Volland/agentic-memory/blob/main/memory-ontology-ladybug-v3.md)
- [RyuGraph](https://github.com/predictable-labs/ryugraph)  
  Fork of Kuzu; embedded property graph database.
- [Lance Graph](https://github.com/lancedb/lance-graph)
- [DuckDB-PGQ](https://github.com/cwida/duckdb-pgq)
- [GraphLite](https://github.com/GraphLite-AI/GraphLite)  
  Embeddable database with ISO GQL support.
- [TuringDB](https://github.com/turing-db/turingdb)  
  High-performance in-memory column-oriented graph engine.
- [Grafeo](https://github.com/GrafeoDB/grafeo)  
  High-performance graph database written in Rust.
- [TuGraph](https://github.com/TuGraph-family/tugraph-db)  
  High-performance graph database.
# 7.4 Query standards
- [PGQL - Property Graph Query Language](https://pgql-lang.org/)  
  Property graph query language related to SQL graph standards.
---
# 8. Graph Visualization
# Python / Streamlit
- [st-cytoscape](https://github.com/vivien000/st-cytoscape?tab=readme-ov-file)
- [st-link-analysis](https://github.com/AlrasheedA/st-link-analysis)  
  Streamlit component for link analysis built with Cytoscape.js.
- [PyVis](https://github.com/WestHealth/pyvis/tree/master)
- [Neo4j Python Graph Visualization](https://github.com/neo4j/python-graph-visualization)
# JavaScript / browser
- ⭐ [3D Force Graph](https://github.com/vasturiano/3d-force-graph?tab=readme-ov-file)  
  Three.js/WebGL force-directed graph visualization.
- ⭐ [Sigma.js](https://github.com/jacomyal/sigma.js)  
  JavaScript library for visualizing large graphs.
- [d3-dag](https://github.com/erikbrinkman/d3-dag)  
  Layout algorithms for directed acyclic graphs.
# Large-scale graph processing
- [Alibaba GraphScope](https://github.com/alibaba/GraphScope)  
  Large-scale graph computing system.
---
# 9. Graph Machine Learning & Embeddings
# Knowledge Graph embeddings
- [DeepSNAP](https://snap.stanford.edu/deepsnap/)
- ⭐ [PyKEEN](https://github.com/pykeen/pykeen)  
  Knowledge graph embedding training and evaluation.
# GNN frameworks
- [DGL](https://github.com/dmlc/dgl)
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)
- [Spektral](https://github.com/danielegrattarola/spektral)
- [TorchDrug](https://github.com/DeepGraphLearning/torchdrug/)
# Hyperdimensional / vector-symbolic approaches
- [TorchHD](https://github.com/hyperdimensional-computing/torchhd)
- [CDL 2026 - Modeling Connected Data with Graphs and Hypervectors](https://github.com/hyperdimensionalcomputingai/cdl-2026)
---
# 10. Research & Articles
# GraphRAG
- [Graph-based metadata filtering for improving vector search in RAG applications](https://blog.langchain.dev/graph-based-metadata-filtering-for-improving-vector-search-in-rag-applications/)
- [Combine Text Embeddings and Knowledge Graph Embeddings in RAG systems](https://towardsdatascience.com/combine-text-embeddings-and-knowledge-graph-embeddings-in-rag-systems-5e6d7e493925)
- [Implementing GraphReader with Neo4j and LangGraph](https://towardsdatascience.com/implementing-graphreader-with-neo4j-and-langgraph-e4c73826a8b7)
- [Understanding Graph-based RAG Systems: GraphRAG and LightRAG](https://generativeai.pub/understanding-graph-based-rag-systems-a-deep-dive-into-graphrag-and-lightrag-daf4f982d7d9?gi=05187b585e3a&source=list---------2-------3a821fcd7c73----------------------------)
# Agentic GraphRAG
- [Efficient and Transferable Agentic Knowledge Graph RAG via Reinforcement Learning](https://arxiv.org/pdf/2509.26383v1)
  - Implementation: https://github.com/Jinyeop3110/KG-R1
- [GraphSearch - Agentic Deep Searching Workflow for GraphRAG](https://github.com/DataArcTech/GraphSearch)
# Enterprise / semantic evolution
- ⭐ [From Data to Decisions: How Knowledge Graphs Are Becoming the Brain of the Modern Enterprise](https://medium.com/@adnanmasood/from-data-to-decisions-how-knowledge-graphs-are-becoming-the-brain-of-the-modern-enterprise-1c3419375501)
- ⭐ [Semantic Spacetime in LadybugDB: Hypergraphs, Metagraphs, and Memory](https://volodymyrpavlyshyn.substack.com/p/semantic-spacetime-in-ladybugdb-hypergraphs)
---
# 11. Entity Linking & Related Components
- [GLinker](https://github.com/Knowledgator/GLinker)  
  Efficient and scalable zero-shot entity linking.
---
# 12. To Investigate / Classify
Keep this section intentionally small. Items should move to a permanent category once evaluated.
- **Google LangExtract**  
  Currently under KG Construction, but evaluate whether its primary role is better classified as extraction / ETL.
- **Hyper-Extract**  
  Evaluate separately for hypergraph and spatio-temporal KG use cases.
- **TorchHD / Hyperdimensional Computing**  
  Adjacent to graph technologies rather than KG technology itself.
---
# 13. Emerging Architecture
The resources above increasingly converge toward a stack broader than a traditional Knowledge Graph:
```text
Unstructured + Structured Enterprise Data
                    │
                    ▼
       Extraction / Entity Linking
                    │
                    ▼
       Ontology / Semantic Layer
                    │
                    ▼
            Knowledge Graph
                    │
       ┌────────────┼────────────┐
       ▼            ▼            ▼
    GraphRAG     Reasoning    Graph Analytics
       │            │            │
       └────────────┼────────────┘
                    ▼
        Context / Agent Memory
                    │
                    ▼
               AI Agents