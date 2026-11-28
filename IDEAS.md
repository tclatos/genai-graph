# 
Implement /home/tcl/prj/genai-graph/docs/studies/BAML_replacemenent_with_LinkML.md
Notes : 
0/As the plan is to replace BAML, some genric functions can be  placed in genai-tk
1/ we can get model capabilities (pdf, ...) through the loaded models.dev database
2/  Consider using  https://github.com/mangiucugna/json_repair  with its new schema mode and llm.with_structured_output( ...include_raw=True) (async def structured_extract(
    llm,
    prompt,
    model: type[BaseModel],
):
    runnable = llm.with_structured_output(
        model,
        include_raw=True,
    )

    result = await runnable.ainvoke(prompt)

    # Fast path
    if result["parsed"] is not None:
        return result["parsed"]

    # Recovery path
    raw_json = extract_json(result["raw"])

    repaired = repair_json(
        raw_json,
        schema=model.model_json_schema(),
        return_objects=True,
    )
)





# There are many new offerings these days around ontologies, and many discussiion about what this term represents now and its relationship with similar concept (such as semantic layer, data schema, data catalog, ..).
Write a 3 pages synthesis, with at least 2 parts : 

1]  Presentation of the concept of ontology , how it evolves, what it represents now. Try to have a classification of the different meanings and connection to new concepts like GraphRAG.

I like this post - take it into account: 
----
" I’ve found myself between two ontology worlds. On one hand, I’ve been working extensively with Palantir Foundry. On the other, I’m immersed in academic research in formal applied ontology.

If you know both worlds, you’ve likely noticed tensions in how the term ontology is used.

I think Foundry is a great platform, and I enjoy working with it. But I began asking: How does Palantir define an ontology?

Palantir’s documentation offered two definitions and an architectural description:

“An Ontology is a categorization of the world.”
“An ontology is an artifact which stores ontological resources or entities.”
An operational layer connecting digital assets to their real-world counterparts.

These help explain Palantir’s approach, but I struggled to find a more detailed definition.

Academic ontology research offers more detailed definitions.

Thomas Gruber described an ontology as “an explicit specification of a conceptualization.”

ISO/IEC 21838-1 defines an ontology in terms of a collection of terms, relational expressions, natural-language definitions, and one or more formal theories capturing their intended interpretations.

Realist approaches, such as BFO, place particular emphasis on accurately representing entities in reality and the relationships among them.

Based on these definitions, I don’t necessarily see two conflicting interpretations, but rather different expectations of what an ontology should be. Palantir’s definitions seem to emphasize categorization and operational functionality, while formal applied ontology places greater emphasis on precise definitions, logical consistency, and the representation of reality.

I think much of the tension between these two worlds stems from these different expectations.

My current thought is that Foundry applies ontological principles to create an operational semantic model. That’s valuable, but it doesn’t necessarily make every Foundry model a formal ontology.

Ultimately, it may be up to the relevant standards organizations and governing bodies to determine which definitions, principles, and requirements are adopted within their respective domains."

--



You can also read :
https://yearofthegraph.xyz/newsletter/2026/09/meaning-traversal-reasoning-action-the-graph-stack-for-agentic-ai-the-year-of-the-graph-newsletter-vol-32-autumn-2026/#mcetoc_1jrnpo84a9
https://medium.com/@adnanmasood/from-data-to-decisions-how-knowledge-graphs-are-becoming-the-brain-of-the-modern-enterprise-1c3419375501

and of course, use your knowledge and document you can find. 


2]  A summary of recent offerings, with short description and how they fit in the classification. You shouls include at least (with an initial classification you should review):
Ontology / knowledge-oriented

Palantir Ontology
Microsoft Fabric IQ Ontology
Databricks Genie Ontology
AWS Context Ontology Accelerator
NVIDIA Auto Ontology
ServiceNow Knowledge Graph

Semantic / business-model layer

Google Looker Semantic Layer / LookML
Salesforce Data 360 Semantic Data Model / Tableau Semantics
Snowflake Semantic Views
SAP's semantic/ontology capabilities
dbt Semantic Layer

Interoperability / standardization

Apache Ossie (incubating), formerly Open Semantic Interchange (OSI)







# Neo4j 
Implement the Neo4j backend studied in /home/tcl/prj/genai-graph/docs/neo4j_backend_integration_study.md.

We will use au Aura instance. It should be the latest version (check...). The  URI and credential are in the .env. 

Convert Ladybug Maps as JSON. 
Focus on the doc-graph first. That's easier.

Try to male something extensible.  We might need to supprt other Cypher compatibe graph DB in the future.


The env viariables are: 
NEO4J_URI
NEO4J_USERNAME
NEO4J_PASSWORD
NEO4J_DATABASE
AURA_INSTANCEID
AURA_INSTANCENAME



# Security
Study https://github.com/openfga/openfga  - Benefit ?  

# Use BAML

We saw when running some error on handlig bad LLM formated JSO?
We have already BAML in gnai-graph, that as a bettter parser. 
TRy to use in in place of langchain "with_structured_output"
/home/tcl/prj/genai-graph/genai_graph/bench/models.py




# replace D3.js with echarts  (graphs, trees, ) ? 
https://echarts.apache.org/examples/en/index.html#chart-type-graph



# Next ? 
https://arxiv.org/abs/2607.11192






# Generalize skills on doc navigation
ex: skills/custom/officeqa-qa/SKILL.md "Targeted Search with `search_sections(query="<query>", document_id="<id>")`**:






# better genai-graph

- Update in genai-graph  the  cli docgraph commands so that they  take into account the new feature related to chunks



- more tests, notably semantic  search. Create test graph in memory ;   Use real LLM

- update doc and skills


Update doc 

# CLI
 ? Merge cli docgraph ls and cli docgraph folders 

 

- need better 'docgraph cat' commmand -> section range, section separator 


# Benchmarks
- Analyse https://github.com/NanoNets/nanoindex and see what can be taken
- Test on:
  FinanceBench (84 SEC filings, avg 143 pagesn ~53,900 pages total) 
  DocBench Legal (51 court filings, avg 54 pages => ~2800 pages )
  OfficeQA Pro (696 Treasury Bulletins, ~89,000-page corpus. 133 questions) 
- Compare with NanoNet, PageIndex, Mistral Agentic Search https://mistral.ai/news/agentic-search/


# Tests
Add https://github.com/cbornet/blockbuster  to detect blocking