# Ontologies, Semantic Layers, and the New “Meaning Stack”

Ontology has re-emerged as a central concept in enterprise data and AI architecture. But the word now covers several quite different things: formal models of meaning, business models, knowledge graphs, analytics semantic layers, and increasingly the context through which AI agents understand and interact with enterprise systems.

The useful question is therefore no longer simply:

> **“Is this an ontology?”**

but rather:

> **“What does it model, how rigorously does it model it, and what can systems or agents do with that meaning?”**

This distinction matters because a metric definition in a BI platform, an OWL domain ontology, a knowledge graph, and an operational model such as Palantir Ontology can all be described as semantic technologies, while solving very different problems.

---

## What an ontology means today

### The original idea

In its academic sense, an ontology is an explicit, machine-processable specification of a domain's concepts and the relationships among them. The classic definition from Thomas Gruber is:

> *“An explicit specification of a conceptualization.”*

An ontology is therefore more than a data model. A data model might say that a table contains a `customer_id`; an ontology attempts to state what a **Customer** is, how it differs from a **Prospect**, **Account**, or **Contact**, how it relates to concepts such as **Order** and **Contract**, and, in stronger forms, which constraints and logical consequences follow from those definitions.

This distinction becomes important when data must be understood consistently across systems, organizations and AI agents.

## Scope, Rigor, Capability: three axes for classifying ontologies

The word *ontology* is now applied to very different artifacts: a metric model, an OWL ontology, a knowledge graph, or an agent's working context. Putting all of them on a single maturity scale hides important differences.

It is clearer to evaluate an offering along three independent dimensions.

| Axis | Question | Range |
|---|---|---|
| **Scope** | What is being modeled? | Metrics and dimensions → business entities → whole-domain concepts |
| **Rigor** | How formal is the model? | Informal glossary → structured model with constraints → logic-based OWL/SHACL and reasoning |
| **Capability** | What can consumers do with it? | Describe → query/traverse → reason → act |

This immediately explains why two products both described as *ontologies* can be fundamentally different.

For example, a formal scientific ontology may score very highly on **rigor** while doing nothing operational. Conversely, an enterprise operational ontology may have relatively pragmatic semantics but score very highly on **capability**, because applications and agents can manipulate the objects it defines.

### Useful archetypes

Rather than maturity levels, we can identify several common archetypes:

| Type | Primarily defines | Typical form |
|---|---|---|
| **Schema / catalog** | What data exists and how it is represented | Tables, columns, types, lineage, owners |
| **Semantic layer** | Consistent analytical and business concepts | Metrics, dimensions, joins, business terms |
| **Business / domain ontology** | Core objects and relationships of a domain | Entity types, properties, relationships, rules |
| **Formal ontology** | Explicit meaning and what logically follows | RDF, RDFS, OWL, SHACL, axioms |
| **Operational ontology** | What people and systems can do with business objects | Objects, state, actions, permissions, functions, workflows |

These categories are neither strictly cumulative nor a maturity hierarchy.

A formal ontology does not have to be operational. An operational ontology does not have to use formal logic. A semantic layer may represent a relatively narrow analytical domain yet define it extremely precisely.

**A useful shorthand is:**

> **A schema primarily describes how data is structured; an ontology explicitly models what domain concepts mean and how they relate; a knowledge graph instantiates those concepts and relationships with real-world entities and facts.**

In practice, the most useful enterprise ontologies are usually scoped, versioned, governed and connected to concrete business use cases rather than attempting to construct a complete philosophical model of the enterprise.

## Well-known ontologies and vocabularies

Ontologies are not new. Established examples illustrate just how broad the spectrum already is.

| Name | Domain | What it really is |
|---|---|---|
| **BFO – Basic Formal Ontology** | Domain-neutral | Upper ontology and ISO/IEC 21838-2 standard; foundation for numerous biomedical and industrial ontologies |
| **DOLCE** | Domain-neutral | Foundational ontology with explicit philosophical and cognitive commitments |
| **SUMO** | Domain-neutral | Broad upper ontology designed to provide common concepts across domains |
| **FIBO – Financial Industry Business Ontology** | Finance | Formal domain ontology using OWL, maintained through EDM Council and OMG |
| **Schema.org** | Web | Pragmatic shared vocabulary for structured web content, rather than a highly axiomatized formal ontology |
| **Wikidata** | General knowledge | Collaborative knowledge graph with its own data model; exportable as RDF but not itself an OWL ontology |
| **DBpedia** | General knowledge | Knowledge graph extracted primarily from Wikipedia, accompanied by a mapped ontology |
| **SNOMED CT** | Clinical | Large clinical terminology with description-logic foundations |
| **Industrial Ontologies Foundry (IOF)** | Manufacturing | BFO-aligned family of ontologies for industrial and manufacturing domains |

This distinction matters: many things commonly called *ontologies* are more accurately vocabularies, terminologies, schemas or knowledge graphs.

The W3C technology stack underpins many formal semantic systems:

- **RDF** for representing facts as graph statements;
- **RDFS** for basic classes and properties;
- **OWL** for richer semantics and logical axioms;
- **SHACL** for validating graph structures and constraints;
- **SKOS** for thesauri, taxonomies and controlled vocabularies.

Many modern semantic-layer and operational-ontology products sit partly or completely outside this traditional stack. That makes bridges such as RDF/OWL import/export increasingly important.

# The new agentic-AI role

The renewed interest in ontology is being accelerated by AI agents.

Retrieval can find documents containing the word *order*. But an agent needs to understand whether *order* means a **Purchase Order**, **Sales Order**, **Work Order**, or something else. It may also need to know the object's current state, what transitions are valid, which system is authoritative, and whether the current user or agent is permitted to modify it.

This creates a progression:

> **Meaning → Traversal → Reasoning → Action**

Ontology can therefore become **a guardrail, not merely more prompt context**.

Instead of asking an LLM to rediscover business meaning repeatedly from documents and instructions, an agent can operate against explicitly defined entities, relationships, constraints and policies.

A useful context layer for agents needs at least three components:

1. **Semantics:** entities, terms, definitions and relationships.
2. **State:** events, workflows, transitions and current system state.
3. **Controls:** permissions, prohibitions, obligations and conditions governing action.

This also helps explain the recent interest in **context graphs**.

A knowledge graph primarily captures entities, facts and relationships. A context graph extends this idea toward the dynamic context surrounding a decision: states, events, interactions, decisions and workflows.

# From data to action: the “Meaning Stack”

A useful way to frame this evolution is:

> **Data → Semantics → Context → Reasoning → Action**

| Layer | Role |
|---|---|
| **Data** | Records, documents, events and observations |
| **Semantics** | What entities, properties and relationships mean |
| **Context** | Relevant semantics combined with current state and applicable policies |
| **Reasoning** | What follows from the available facts, rules and situation |
| **Action** | What an agent or application is able and authorized to do |

Traditional data platforms concentrated largely on **Data**.

BI semantic layers added governed **Semantics**.

Knowledge graphs made relationships explicit and traversable.

The emerging agentic architecture increasingly needs **Context, Reasoning and Action** as well.

This explains why technologies that historically evolved separately are now converging around a similar architectural problem.

## GraphRAG and ontologies

GraphRAG retrieves entities, relationships, communities and paths rather than relying solely on isolated text chunks.

This is valuable when an answer spans multiple objects and sources, for example:

> Supplier → component → product → regulation → shipment → geopolitical risk event.

An ontology can strengthen GraphRAG in four important ways:

1. **Disambiguation**  
   Distinguish concepts such as *customer*, *prospect*, *account* and *contact* according to their business meaning rather than text similarity alone.

2. **Grounding**  
   Connect extracted entities to authoritative definitions, identifiers and systems of record.

3. **Constraint**  
   Define valid relationships, states, classifications or interpretations and reject semantically invalid combinations.

4. **Operational governance**  
   When combined with policy and authorization systems, use this context to constrain what an agent may retrieve, infer, recommend or do.

Ontology therefore need not replace retrieval or GraphRAG. It can provide the semantic structure within which retrieval and agent reasoning operate.

# 2. Recent offerings and where they fit

Current offerings occupy very different positions on the **Scope × Rigor × Capability** landscape.

The classifications below are deliberately stricter than vendor marketing. A product is treated as an ontology platform only where it models domain concepts and relationships beyond simply metrics, datasets and joins.

## Ontology and operational-context platforms

| Offering | In one line | Classification |
|---|---|---|
| **Palantir Ontology** | Objects, properties, links, actions, functions and security integrated into an operational business layer | **Operational ontology**: broad business scope and high operational capability; semantics are pragmatic rather than primarily formal |
| **SAP knowledge graph / ontology capabilities** | Business objects and semantics connected to SAP's transactional landscape and increasingly exposed as context to AI | **Business/operational ontology** closely tied to enterprise applications |
| **Microsoft Fabric IQ Ontology** | Business entities, relationships and rules connected to enterprise data in OneLake | **Business/domain ontology**, with bridges toward formal semantic models |
| **AWS Context Ontology Accelerator** | Ontology engineering for enterprise AI context using semantic models and graph technologies | **Formal ontology / context tooling**, oriented toward agent grounding |

The important architectural distinction is that these offerings aim beyond simply agreeing on the calculation of *Net Revenue*. They attempt to model business **objects**, their relationships, and in some cases the operations that can be performed upon them.

## Knowledge graphs and ontology-authoring tools

| Offering | In one line | Classification |
|---|---|---|
| **ServiceNow Knowledge Graph** | Connects enterprise entities and relationships across services, applications, infrastructure and workflows | **Operational knowledge graph**; ontology-like service model but not simply a traditional formal ontology |
| **NVIDIA Auto Ontology** | Automatically derives ontology-like semantic structures from enterprise information for AI applications | **Ontology authoring accelerator**, rather than an enterprise ontology platform |

The ServiceNow Knowledge Graph is particularly interesting in the agentic context because ServiceNow already has strongly structured operational entities through CMDB/CSDM, services, assets, incidents and workflows.

The distinction illustrates an important principle:

> **A knowledge graph is not automatically an ontology, and an ontology is not automatically a knowledge graph.**

The ontology defines the conceptual structure. The graph can instantiate it with real entities and relationships.

# Semantic layers

## Databricks Genie Ontology

Databricks Genie Ontology brings together curated semantics, governed data, metric definitions and instructions for conversational analytics.

**Our classification:** primarily an **AI-oriented semantic/context layer**, although the use of *ontology* reflects a broader ambition than a conventional BI metrics layer.

Its importance is less whether it satisfies the philosophical definition of an ontology and more that semantic knowledge is made directly consumable by AI.

## Snowflake Semantic Views

Snowflake Semantic Views define **business entities, relationships, dimensions, facts and metrics as native schema-level objects**, consumable through SQL, BI and AI workloads.

**Our classification:** **warehouse-native semantic layer**.

It goes beyond a simple metric registry because entities and relationships are explicit, but its primary goal remains governed analytical semantics rather than general-purpose domain reasoning.

## dbt Semantic Layer

The dbt Semantic Layer provides centrally governed definitions of business metrics connected to version-controlled dbt models.

**Our classification:** **analytics-engineering semantic layer**.

Its strength is consistency and software-engineering governance of analytical definitions, rather than ontology-level modeling of arbitrary business objects.

## Google Looker Semantic Layer

Looker uses LookML to express governed metrics, calculations, business concepts and relationships that can be shared across BI and increasingly AI applications. Google positions it as an **open semantic layer** that provides business context to users and LLM-based systems.

**Our classification:** **analytical/business semantic layer**.

An interesting adjacent development is integration with BigQuery Graph. Looker semantic models can contribute topology, joins, dimensions and measures that are represented through graph structures, bringing analytical semantics closer to entity/relationship navigation.

## Salesforce Data 360 Semantic Data Model

Salesforce Data 360 Semantic Data Model provides governed business semantics over enterprise data and is intended to make that meaning understandable by both humans and AI agents.

**Our classification:** **business semantic layer**, with potential to move toward domain ontology where the model spans business entities and their relationships.

This distinction is especially relevant because Salesforce's operational CRM model already contains rich objects such as Account, Contact, Opportunity, Lead and Case.

## Tableau Semantic Data Model / Tableau Semantics

Tableau Semantics provides reusable analytical definitions, relationships, calculations and metrics for analytics and AI consumers.

**Our classification:** **analytical semantic layer**.

The distinction between Salesforce Data 360 Semantic Data Model and Tableau Semantics also illustrates why *semantic layer* itself is becoming an overloaded term: one can model enterprise business semantics, while another concentrates on analytical interpretation.

# Interoperability: Apache Ossie

Apache Ossie, formerly Open Semantic Interchange (OSI), addresses a different problem: **portability of semantic definitions across platforms**.

It defines a vendor-neutral representation for semantic models including concepts such as:

- datasets,
- fields,
- dimensions,
- metrics,
- and relationships.

Its primary target is the analytics, BI and AI semantic layer rather than general-purpose logical knowledge representation.

Consequently, Apache Ossie should not be seen as a replacement for RDF, OWL or SHACL.

They address different layers:

> **RDF/OWL/SHACL provide general-purpose semantic and logical knowledge representation; Apache Ossie targets portable analytical and business semantics.**

The potential value is significant. A definition such as *Active Customer*, *Qualified Opportunity* or *Net Revenue* could be defined once and consumed consistently across data platforms, BI tools and AI agents.

# 3. Comparing the landscape

The three-axis framework helps avoid treating all these offerings as equivalent. For example: 

| Ontology/Offering | Scope | Rigor | Capability | Main orientation |
|---|---|---|---|---|
| FIBO | Domain | High | Reason | Formal semantics |
| Palantir Ontology | Enterprise objects | Structured / pragmatic | **Act** | Operational |
| Microsoft Fabric IQ Ontology | Business/domain | Structured + formal bridges | Traverse / reason | AI & data context |
| AWS Context Ontology Accelerator | Domain | Formal | Reason/query | AI context |
| ServiceNow Knowledge Graph | Enterprise/service objects | Structured | Traverse / act | Operational context |
| Databricks Genie Ontology | Analytical/business | Structured | Query/reason | AI analytics |
| Snowflake Semantic Views | Analytical/business | Structured | Query | Data/AI semantics |
| Google Looker Semantic Layer | Analytical/business | Structured | Query | BI/AI semantics |
| Salesforce Data 360 Semantic Data Model | Business | Structured | Query/contextualize | CRM/agent semantics |
| dbt Semantic Layer | Metrics/business | Structured | Query | Analytics engineering |
| Apache Ossie | Analytical semantics | Explicit interchange model | Exchange | Interoperability |


# 4. Risks and a pragmatic path

The main risk in the current enthusiasm is **semantic inflation**: calling every schema, catalog, metric definition, graph or metadata repository an *ontology*.

Doing so obscures genuine differences in scope, rigor and governance.

Generative AI amplifies this risk. An LLM can generate a plausible class hierarchy, entity model or RDF representation in minutes. Producing one is therefore becoming cheap.

Determining whether that model accurately represents the enterprise is not.

Questions such as these remain fundamentally important:

- Is a *Customer* the same concept in CRM and billing?
- Can an *Order* exist without an active *Contract*?
- Which system owns a particular property?
- When does a *Prospect* become a *Customer*?
- Can an AI agent change an order's state?
- Which relationships are asserted facts and which are inferred?
- What happens when the underlying applications or business processes change?

The difficult work therefore moves from **creating semantic structures** toward **validating, governing, maintaining and operationalizing them**.

## A pragmatic adoption path

The most durable enterprise approach is incremental.

1. **Start with a bounded domain.**  
   Select a concrete problem such as Customer, Product, Contract, Asset or Supplier instead of attempting an enterprise-wide ontology.

2. **Identify authoritative objects and metrics.**  
   Determine which CRM, ERP, PLM, CMDB, lakehouse or other system owns each concept.

3. **Reuse established semantics where possible.**  
   Adopt FIBO, Schema.org, IOF or appropriate industry standards instead of redefining mature concepts unnecessarily.

4. **Model explicit meaning and relationships.**  
   Separate semantic distinctions that applications commonly hide in tables, fields or documentation.

5. **Instantiate a graph where relationships matter.**  
   Use a knowledge graph when navigation, multi-hop relationships, reasoning or provenance justify it.

6. **Add state and operational context.**  
   Connect the semantic model to events, workflows, statuses and system interactions.

7. **Add controls before actions.**  
   Make permissions, policies and allowed transitions part of the context available to agents.

8. **Expose governed context to AI.**  
   Let agents retrieve and reason over explicit enterprise semantics rather than reconstructing business meaning from prompts on every interaction.

9. **Adopt interoperability where it creates value.**  
   Use standards such as RDF/OWL/SHACL for formal semantic interoperability and Apache Ossie where portable analytical semantics across BI, data and AI platforms are required.

10. **Govern the model as a living asset.**  
    Version definitions and relationships, maintain provenance, assign ownership and validate changes against real applications and business processes.

# Conclusion: from data architecture to meaning architecture

The current revival of ontology is not simply a return to Semantic Web ideas from twenty years ago.

Several previously separate technology families are converging:

- **data catalogs** know what data exists;
- **semantic layers** define consistent business interpretation;
- **ontologies** make concepts and relationships explicit;
- **knowledge graphs** instantiate and connect those concepts;
- **context layers** combine meaning with current state;
- **policy and operational models** constrain what can happen;
- **AI agents** consume all of this to reason and act.

The architectural progression is therefore becoming:

> **Data → Semantics → Context → Reasoning → Action**

This also explains the simultaneous emergence of offerings such as Palantir Ontology, Microsoft Fabric IQ Ontology, Databricks Genie Ontology, ServiceNow Knowledge Graph, Snowflake Semantic Views, Google Looker Semantic Layer and Salesforce Data 360 Semantic Data Model. They approach the problem from different directions, and should not all be labelled *ontologies*, but they reflect the same architectural pressure: **AI systems need governed business meaning, not just access to data.**

For enterprise AI, that may be the most important change. The next generation of agent platforms will not differentiate only on the quality of their models or retrieval pipelines, but increasingly on the quality of the **meaning and context layer through which those models understand, reason about, and act on the enterprise**.
