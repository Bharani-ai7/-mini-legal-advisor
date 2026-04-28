"""
Mini Legal Advisor — RAG Pipeline
4-Agent system: Domain Detector → Retriever → MCP Agent → Generator
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
logger = logging.getLogger(__name__)

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "../data/chroma_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

# ---------------------------------------------------------------------------
# Pre-loaded knowledge base — 10+ Indian legal topics
# ---------------------------------------------------------------------------
SAMPLE_LEGAL_DOCS: List[Dict[str, str]] = [
    {
        "content": (
            "Indian Contract Act 1872: A contract is an agreement enforceable by law. "
            "Essential elements include offer, acceptance, lawful consideration, competent parties, "
            "free consent, lawful object, not expressly declared void. Section 10 defines a valid "
            "contract. Void agreements include agreements in restraint of trade (Section 27), "
            "agreements in restraint of marriage (Section 26), and wagering agreements (Section 30). "
            "Breach of contract entitles the aggrieved party to damages, specific performance, or injunction."
        ),
        "source": "Indian Contract Act, 1872",
        "domain": "Civil",
    },
    {
        "content": (
            "Indian Penal Code Section 302 — Murder: Whoever commits murder shall be punished "
            "with death, or imprisonment for life, and shall also be liable to fine. "
            "Murder is defined under Section 300 as culpable homicide amounting to murder when "
            "the act is done with intention to cause death, or with intention to cause such bodily "
            "injury as the offender knows to be likely to cause death of the person. "
            "Exceptions include grave and sudden provocation, right of private defence, "
            "acts of public servants, sudden fights without premeditation, and consent of victim."
        ),
        "source": "Indian Penal Code, Section 302",
        "domain": "Criminal",
    },
    {
        "content": (
            "Indian Penal Code Section 376 — Rape: Whoever commits rape shall be punished with "
            "rigorous imprisonment of not less than ten years but which may extend to imprisonment "
            "for life, and shall also be liable to fine. Section 375 defines rape. "
            "POCSO Act 2012 provides enhanced protection for children under 18 years. "
            "Section 376A provides punishment of not less than 20 years to death if rape causes "
            "death or persistent vegetative state. Section 376D covers gang rape with minimum 20 years."
        ),
        "source": "Indian Penal Code, Section 376",
        "domain": "Criminal",
    },
    {
        "content": (
            "Indian Penal Code Section 420 — Cheating and dishonestly inducing delivery of property: "
            "Whoever cheats and thereby dishonestly induces the person deceived to deliver any property, "
            "or to make, alter or destroy the whole or any part of a valuable security, or anything "
            "signed or sealed which is capable of being converted into a valuable security, "
            "shall be punished with imprisonment of either description for a term which may extend "
            "to seven years, and shall also be liable to fine. Section 415 defines cheating."
        ),
        "source": "Indian Penal Code, Section 420",
        "domain": "Criminal",
    },
    {
        "content": (
            "Consumer Protection Act 2019: This Act provides for protection of the interests of consumers "
            "and establishes authorities for timely and effective administration and settlement of "
            "consumer disputes. Key features: Central Consumer Protection Authority (CCPA), "
            "e-commerce regulation, product liability provisions, mediation, "
            "District Commission (up to 1 crore), State Commission (1 crore to 10 crore), "
            "National Commission (above 10 crore). Complaint can be filed within 2 years of cause of action. "
            "Unfair trade practices and misleading advertisements are prohibited."
        ),
        "source": "Consumer Protection Act, 2019",
        "domain": "Civil",
    },
    {
        "content": (
            "Right to Information Act 2005 (RTI): Every citizen has the right to request information "
            "from any public authority. Public Information Officers (PIO) must respond within 30 days "
            "(48 hours for life/liberty matters). Exemptions include national security, cabinet papers, "
            "third-party information, and information that impedes investigation. "
            "First appeal lies to senior officer within 30 days. "
            "Second appeal to Central/State Information Commission within 90 days. "
            "Penalty for delay: Rs. 250 per day up to Rs. 25,000. "
            "Information Commissions can award compensation."
        ),
        "source": "Right to Information Act, 2005",
        "domain": "Constitutional",
    },
    {
        "content": (
            "Labour Laws — Payment of Gratuity Act 1972: Gratuity is payable to an employee on "
            "termination after 5 years of continuous service (death/disability exempt from 5-year rule). "
            "Formula: Last drawn salary × 15/26 × Number of years of service. "
            "Maximum gratuity is Rs. 20 lakhs. "
            "Minimum Wages Act 1948: Establishes minimum wage for scheduled employment. "
            "Maternity Benefit Act 1961: 26 weeks paid maternity leave for establishments with 10+ workers. "
            "Factories Act 1948: Regulates working hours (48 hours/week), safety, health, welfare."
        ),
        "source": "Labour Laws — Gratuity, Minimum Wages, Maternity, Factories Acts",
        "domain": "Labour",
    },
    {
        "content": (
            "Transfer of Property Act 1882: Governs transfer of immovable property in India. "
            "Section 54 defines Sale — transfer of ownership in exchange for price. "
            "A sale of immovable property of value Rs. 100 or more must be by registered document. "
            "Section 105 defines Lease — transfer of right to enjoy property for a price. "
            "Section 122 defines Gift — transfer without consideration. "
            "Section 58 defines Mortgage — transfer of interest in property to secure repayment. "
            "Doctrine of part performance (Section 53A) protects transferee in possession."
        ),
        "source": "Transfer of Property Act, 1882",
        "domain": "Property",
    },
    {
        "content": (
            "Hindu Marriage Act 1955: Applies to Hindus, Buddhists, Jains, Sikhs. "
            "Conditions for valid marriage: bridegroom 21 years, bride 18 years, neither party has living "
            "spouse, parties are not within prohibited degrees of relationship. "
            "Grounds for divorce (Section 13): adultery, cruelty, desertion (2 years), conversion, "
            "unsoundness of mind, leprosy, venereal disease, renunciation, presumption of death. "
            "Mutual consent divorce under Section 13B requires 1-year separation and 6-month cooling period. "
            "Section 9 — Restitution of conjugal rights."
        ),
        "source": "Hindu Marriage Act, 1955",
        "domain": "Family",
    },
    {
        "content": (
            "Companies Act 2013: Governs incorporation, regulation, and winding up of companies. "
            "A private company requires minimum 2 directors, public company minimum 3. "
            "One Person Company allowed with single director/shareholder. "
            "Section 166 — Directors' duties include acting in good faith, avoiding conflicts of interest. "
            "Section 135 — Corporate Social Responsibility: Companies with net worth Rs. 500 crore or "
            "turnover Rs. 1000 crore or net profit Rs. 5 crore must spend 2% of average net profit on CSR. "
            "National Company Law Tribunal (NCLT) adjudicates company disputes."
        ),
        "source": "Companies Act, 2013",
        "domain": "Corporate",
    },
    {
        "content": (
            "Constitution of India — Fundamental Rights: "
            "Article 14 — Right to Equality: The State shall not deny to any person equality before law. "
            "Article 15 — Prohibition of Discrimination on grounds of religion, race, caste, sex, place of birth. "
            "Article 19 — Protection of Freedom of Speech, Assembly, Movement, Profession. "
            "Article 21 — Protection of Life and Personal Liberty: No person shall be deprived of his life "
            "or personal liberty except according to procedure established by law. "
            "Article 32 — Right to Constitutional Remedies: Dr. Ambedkar called it the heart and soul of the Constitution. "
            "Writs: Habeas Corpus, Mandamus, Certiorari, Prohibition, Quo Warranto."
        ),
        "source": "Constitution of India — Articles 14, 15, 19, 21, 32",
        "domain": "Constitutional",
    },
    {
        "content": (
            "Information Technology Act 2000 (IT Act): Provides legal recognition for electronic transactions. "
            "Section 43 — Penalty for damage to computer systems without permission (civil liability). "
            "Section 66 — Computer related offences: imprisonment up to 3 years or fine up to 5 lakhs. "
            "Section 66A (struck down by SC in Shreya Singhal case 2015) — Offensive online messages. "
            "Section 66C — Identity theft: 3 years + fine. "
            "Section 66D — Cheating by impersonation using computer: 3 years + fine. "
            "Section 72 — Breach of confidentiality and privacy: 2 years + fine. "
            "Section 67 — Publishing obscene material: 3 years + fine."
        ),
        "source": "Information Technology Act, 2000",
        "domain": "Corporate",
    },
]


class LegalRAGPipeline:
    """
    4-Agent RAG pipeline for Indian law queries.
    Agent 1: Domain Detector
    Agent 2: Retriever (ChromaDB)
    Agent 3: MCP Context Agent
    Agent 4: Generator (LLM or fallback)
    """

    DOMAIN_KEYWORDS: Dict[str, List[str]] = {
        "Criminal": [
            "murder", "theft", "rape", "ipc", "fir", "arrest", "bail", "crime",
            "cheating", "fraud", "assault", "kidnap", "extortion", "bribe", "crpc",
            "section 302", "section 376", "section 420", "pocso", "dowry",
        ],
        "Civil": [
            "contract", "agreement", "breach", "damages", "suit", "plaintiff",
            "consumer", "complaint", "refund", "deficiency", "service", "warranty",
            "negligence", "tort", "liability",
        ],
        "Corporate": [
            "company", "director", "shareholder", "incorporation", "mca", "sebi",
            "csr", "ipo", "merger", "acquisition", "insolvency", "ibc", "nclt",
            "it act", "cyber", "data", "hacking", "digital",
        ],
        "Family": [
            "divorce", "marriage", "custody", "alimony", "maintenance", "adoption",
            "inheritance", "will", "succession", "hindu", "muslim personal law",
            "guardianship", "domestic violence",
        ],
        "Property": [
            "property", "land", "sale deed", "lease", "rent", "mortgage", "transfer",
            "registration", "stamp duty", "possession", "encroachment", "easement",
            "trespass",
        ],
        "Labour": [
            "employment", "salary", "wages", "gratuity", "pf", "esi", "layoff",
            "retrenchment", "maternity", "workmen", "factory", "trade union",
            "minimum wage", "overtime", "termination",
        ],
        "Constitutional": [
            "constitution", "fundamental rights", "article", "writ", "habeas corpus",
            "pil", "rti", "right to information", "freedom", "equality", "discrimination",
            "high court", "supreme court", "petition",
        ],
    }

    def __init__(self, chroma_path: Optional[str] = None) -> None:
        self.chroma_path = Path(chroma_path or CHROMA_DB_PATH)
        self.chroma_path.mkdir(parents=True, exist_ok=True)

        logger.info("Initialising embeddings model: %s", EMBEDDING_MODEL)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("Setting up ChromaDB at: %s", self.chroma_path)
        self.vectorstore = Chroma(
            collection_name="legal_docs",
            embedding_function=self.embeddings,
            persist_directory=str(self.chroma_path),
        )

        # Pre-load sample docs only if the collection is empty
        self._preload_sample_docs()

        # LLM (best-effort)
        self.llm = self._load_llm()

        logger.info(
            "LegalRAGPipeline ready. LLM: %s",
            type(self.llm).__name__ if self.llm else "None (fallback mode)",
        )

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _preload_sample_docs(self) -> None:
        """Insert sample Indian legal docs into ChromaDB if collection is empty."""
        try:
            existing = self.vectorstore.get()
            if existing and existing.get("ids"):
                logger.info(
                    "ChromaDB already has %d documents — skipping pre-load.",
                    len(existing["ids"]),
                )
                return
        except Exception:
            pass  # If get() fails treat as empty

        logger.info("Pre-loading %d sample legal documents into ChromaDB …", len(SAMPLE_LEGAL_DOCS))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        docs: List[Document] = []
        for item in SAMPLE_LEGAL_DOCS:
            chunks = splitter.create_documents(
                [item["content"]],
                metadatas=[{"source": item["source"], "domain": item["domain"]}],
            )
            docs.extend(chunks)

        self.vectorstore.add_documents(docs)
        logger.info("Pre-loaded %d chunks into ChromaDB.", len(docs))

    def _load_llm(self) -> Optional[Any]:
        """Try Groq → OpenAI → Ollama → None."""
        # 1. Groq
        groq_key = os.getenv("GROQ_API_KEY", "")
        if groq_key and groq_key != "your_groq_api_key_here":
            try:
                from langchain_groq import ChatGroq

                llm = ChatGroq(
                    api_key=groq_key,
                    model=GROQ_MODEL,
                    temperature=0.2,
                    max_tokens=1024,
                )
                logger.info("LLM loaded: Groq (%s)", GROQ_MODEL)
                return llm
            except Exception as exc:
                logger.warning("Groq LLM failed: %s", exc)

        # 2. OpenAI
        openai_key = os.getenv("OPENAI_API_KEY", "")
        if openai_key and openai_key != "your_openai_api_key_here":
            try:
                from langchain_community.chat_models import ChatOpenAI

                llm = ChatOpenAI(api_key=openai_key, model="gpt-3.5-turbo", temperature=0.2)
                logger.info("LLM loaded: OpenAI GPT-3.5-turbo")
                return llm
            except Exception as exc:
                logger.warning("OpenAI LLM failed: %s", exc)

        # 3. Ollama (local)
        try:
            from langchain_community.llms import Ollama

            llm = Ollama(model="llama3", base_url="http://localhost:11434")
            logger.info("LLM loaded: Ollama llama3")
            return llm
        except Exception as exc:
            logger.warning("Ollama LLM not available: %s", exc)

        logger.warning("No LLM available — running in retrieval-only fallback mode.")
        return None

    # ------------------------------------------------------------------
    # Agent 1: Domain Detector
    # ------------------------------------------------------------------

    def _agent_detect_domain(self, query: str, hint: str = "General") -> str:
        """Detect the legal domain from the query text using keyword matching."""
        query_lower = query.lower()
        scores: Dict[str, int] = {}
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            if score:
                scores[domain] = score

        if not scores:
            return hint if hint and hint != "General" else "General"

        detected = max(scores, key=lambda d: scores[d])
        logger.debug("Agent 1 detected domain: %s (scores: %s)", detected, scores)
        return detected

    # ------------------------------------------------------------------
    # Agent 2: Retriever
    # ------------------------------------------------------------------

    def _agent_retrieve(self, query: str, domain: str, k: int = 4) -> List[Document]:
        """Retrieve top-k relevant chunks from ChromaDB."""
        try:
            retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
            docs = retriever.invoke(query)
            logger.debug("Agent 2 retrieved %d documents.", len(docs))
            return docs
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Agent 3: MCP Context Agent (injected from outside)
    # ------------------------------------------------------------------

    def _agent_build_context(self, history_summary: str, docs: List[Document]) -> str:
        """Merge conversation history with retrieved document context."""
        doc_ctx = "\n\n".join(
            f"[{d.metadata.get('source', 'Legal Document')}]\n{d.page_content}" for d in docs
        )
        return f"{doc_ctx}\n\n--- Conversation History ---\n{history_summary}"

    # ------------------------------------------------------------------
    # Agent 4: Generator
    # ------------------------------------------------------------------

    def _agent_generate(
        self,
        query: str,
        domain: str,
        context: str,
        docs: List[Document],
    ) -> Dict[str, Any]:
        """Generate the final answer using direct LLM invocation or fallback."""

        # --- LLM path (direct invocation — no deprecated chains) ---
        if self.llm:
            try:
                from langchain_core.messages import HumanMessage

                ctx_text = "\n\n".join(
                    f"[{d.metadata.get('source', 'Legal Document')}]\n{d.page_content}"
                    for d in docs
                )
                prompt_text = (
                    "You are an expert Indian legal advisor AI.\n"
                    "Use the following retrieved context to answer the legal question.\n"
                    "Be precise, cite relevant acts/sections, and remain educational.\n\n"
                    f"Legal Domain: {domain}\n\n"
                    f"Retrieved Context:\n{ctx_text}\n\n"
                    f"Conversation History (last 5 turns):\n{context}\n\n"
                    f"User Question: {query}\n\n"
                    "Provide a structured answer covering:\n"
                    "1. Direct answer\n"
                    "2. Relevant legal sections/acts\n"
                    "3. Practical implications\n"
                    "4. A brief disclaimer\n\n"
                    "Answer:"
                )
                response = self.llm.invoke([HumanMessage(content=prompt_text)])
                answer = response.content if hasattr(response, "content") else str(response)
                return {
                    "answer": answer,
                    "sources": self._format_sources(docs),
                    "confidence": 0.87,
                    "llm_used": True,
                }
            except Exception as exc:
                logger.error("LLM generation failed: %s", exc)

        # --- Fallback: retrieval-only answer ---
        if docs:
            combined = "\n\n".join(d.page_content for d in docs[:3])
            answer = (
                f"Based on Indian law documents retrieved for your query about '{query}':\n\n"
                f"{combined[:1200]}\n\n"
                "⚠️ Note: This answer is generated from indexed legal texts. "
                "For a more detailed answer, please configure a valid GROQ_API_KEY."
            )
            return {
                "answer": answer,
                "sources": self._format_sources(docs),
                "confidence": 0.55,
                "llm_used": False,
            }

        return {
            "answer": (
                "I could not find relevant information for your query in the current knowledge base. "
                "Please try uploading relevant legal documents or rephrase your question."
            ),
            "sources": [],
            "confidence": 0.1,
            "llm_used": False,
        }

    # ------------------------------------------------------------------
    # Public query method (orchestrates all 4 agents)
    # ------------------------------------------------------------------

    def query(
        self,
        query: str,
        session_id: str,
        legal_domain: str = "General",
        context: str = "",
    ) -> Dict[str, Any]:
        """
        Run the full 4-agent pipeline and return the structured result.
        """
        logger.info("Query received [session=%s]: %s", session_id, query[:80])

        # Agent 1 — Domain Detection
        detected_domain = self._agent_detect_domain(query, hint=legal_domain)

        # Agent 2 — Retrieval
        docs = self._agent_retrieve(query, detected_domain)

        # Agent 3 — MCP Context merge
        merged_context = self._agent_build_context(context, docs)

        # Agent 4 — Generation
        result = self._agent_generate(query, detected_domain, merged_context, docs)

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "domain": detected_domain,
            "confidence": result["confidence"],
        }

    # ------------------------------------------------------------------
    # Document indexing
    # ------------------------------------------------------------------

    def index_document(self, file_path: str) -> Dict[str, Any]:
        """
        Load a PDF, TXT, or DOCX file, split into chunks, and add to vectorstore.
        Returns a summary dict with chunk count.
        """
        path = Path(file_path)
        suffix = path.suffix.lower()
        logger.info("Indexing document: %s", path.name)

        try:
            if suffix == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                raw_text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )
            elif suffix == ".txt":
                raw_text = path.read_text(encoding="utf-8", errors="ignore")
            elif suffix == ".docx":
                import docx2txt

                raw_text = docx2txt.process(str(path))
            else:
                raise ValueError(f"Unsupported file type: {suffix}")

            if not raw_text.strip():
                raise ValueError("Document appears to be empty or unreadable.")

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
            )
            chunks = splitter.create_documents(
                [raw_text],
                metadatas=[{"source": path.name, "domain": "Uploaded"}],
            )

            self.vectorstore.add_documents(chunks)
            logger.info("Indexed %d chunks from %s", len(chunks), path.name)
            return {"status": "success", "file": path.name, "chunks": len(chunks)}

        except Exception as exc:
            logger.error("Failed to index %s: %s", path.name, exc)
            raise RuntimeError(f"Document indexing failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _format_sources(self, docs: List[Document]) -> List[Dict[str, str]]:
        """Convert Document objects to a list of source dicts for API response."""
        seen: set = set()
        sources: List[Dict[str, str]] = []
        for doc in docs:
            src = doc.metadata.get("source", "Legal Knowledge Base")
            domain = doc.metadata.get("domain", "General")
            if src not in seen:
                seen.add(src)
                sources.append({"source": src, "domain": domain, "excerpt": doc.page_content[:200]})
        return sources
