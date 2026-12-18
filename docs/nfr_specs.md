# Non-Functional Requirements (NFR) & Scientific SOTA Reference Registry

Questo documento definisce formalmente le **soglie minime NFR** di accuratezza, robustezza, coerenza matematica e isolamento architetturale per la validazione **Phase 7** (cfr. [TODO.md](file:///Users/lucapodavini/Projects/master-thesis/docs/TODO.md)) e i corrispondenti benchmark **SOTA** verificati in letteratura. Le stesse soglie sono codificate in [nfr_registry.py](file:///Users/lucapodavini/Projects/master-thesis/src/nfr_registry.py) e verificate automaticamente da `pytest`, `scripts/run_benchmarks.py` e `notebooks/evaluation.ipynb`.

---

## 1. NFR per Singoli Layer (Livello 1 — Test Sintetici di Isolamento)

| Layer | Metrica | Soglia NFR | Riferimento SOTA in Letteratura |
| :--- | :--- | :---: | :--- |
| `VLMPerceptionSystem` | Gradiente dropout eteroschedastico ($\Delta P_{\text{drop}}$ bordo/lontano vs centro/vicino) | $\ge 0.15$ | COCO $\text{AP}_S=24.1\%$ vs $\text{AP}_L=58.2\%$ (Lin et al., ECCV 2014); VSR (Liu et al., TACL 2023) |
| `IntraFrameQSRSanitizer` | Tasso di output privo di cicli DAG e conflitti intra-dominio | $= 100.0\%$ | MaxSAT QCN exact consistency (Condotta et al., AIJ 2016; Cohn & Hazarika, 2001) |
| `IntraFrameQSRSanitizer` | Rigetto inversioni illegali di *support-rank* (ARO *role-swap*) | $\ge 95.0\%$ | Raw VLMs ARO Relation Accuracy $58-72\%$ (Yuksekgonul et al., ICLR 2023) |
| `SemanticTemporalFilter` | Sopravvivenza burst sintetici entro $\tau_p = 0.5\text{ s}$ a $2, 5, 10\text{ Hz}$ | $= 100.0\%$ | DeepSORT `max_age` $3-10$f / Memoria iconica $300-500\text{ ms}$ (Wojke et al., 2017; Baddeley, 1992) |
| `SemanticTemporalFilter` | Soppressione FP spurie 1-frame (oggetti e nuove relazioni) | $\ge 95.0\%$ | CHAIR$_i$ ridotto $28\% \to 14\%$ (Rohrbach et al., 2018; Zhou et al., ICLR 2024 LURE) |
| `RelationalInferenceEngine` | Esattezza chiusura deduttiva e 0 coppie antipodali su DAG | $= 100.0\%$ | Chiusura RCC-8 / Freksa (Randell et al., KR 1992; Freksa, 1992) |
| `SpatialConsistencyValidator` | Falsi positivi su rotazioni/traslazioni 6-DOF GT pure ($360^\circ$) | $= 0.0\%$ | Invarianti direzionali egocentrici (Freksa, 1992; Mor & Indelman, IROS 2023) |
| `TopologicalBayesFilter` (*Tempered Gating*) | Rapporto attenuazione KL ($D_{\text{KL}}^{\text{gated}} / D_{\text{KL}}^{\text{ungated}}$) su frame corrotto | $\le 0.70$ | SafeBayes / Tempered Posteriors (Grünwald & Van Ommen, 2017; Miller & Dunson, JASA 2019) |
| `TopologicalBayesFilter` (*Weighted IDF-Jaccard*) | Margine discriminazione landmark rari vs comuni (*Twin Rooms*) | $\ge 0.15$ | FAB-MAP Chow-Liu / TF-IDF Place Recognition (Cummins & Newman, IJRR 2008) |
| `ActiveExplorationController` | Accessi a coordinate cartesiane globali (`Zero Metric Leakage`) | $= 0$ | Spatial Semantic Hierarchy (Kuipers, AIJ 2000; Dudek et al., IEEE T-RA 1991) |

---

## 2. NFR per Pipeline Complete (Livelli 2–4 — Ablation `A -> B1 -> B2 -> B3 -> C`)

| Metrica End-to-End | Soglia NFR (Config `B3` / `C`) | Dominanza Attesa | Riferimento SOTA in Letteratura |
| :--- | :---: | :---: | :--- |
| **Flickering Rate** ($1 - \bar{J}_{\text{consec}}$) | $\le 0.25$ | `B1 < A` | $0.18-0.28$ su open-vocab scene graphs (Gu et al., ICRA 2024 *ConceptGraphs*) |
| **Object Permanence Recall** (in-flight) | $\ge 75.0\%$ | `B1 > A` | $78-92\%$ short-term occlusion tracking (Wojke et al., ICIP 2017 *DeepSORT*) |
| **CHAIR$_i$ Object Hallucination FP Rate** | $\le 15.0\%$ | `B1 < A` | $12-28\%$ raw LVLMs $\to 6-14\%$ post-mitigation (POPE Li 2023; VCD Leng 2024) |
| **Relation Recall vs GT** | $\ge 65.0\%$ | `B2 > B1` | $62-72\%$ spatial reasoning (Liu et al., TACL 2023 *VSR*; Chen et al., CVPR 2024 *SpatialVLM*) |
| **Relation Precision vs GT** | $\ge 75.0\%$ | `B2 >= B1 - 5%` | $65-78\%$ relation grounding (Wu et al., ICML 2024 *R-Bench*; ARO 2023) |
| **Viewpoint Granularity Ratio** ($|\mathcal{V}|/|\mathcal{V}_{\text{oracle}}|$) | $[0.60, 1.60]$ | `B3` più vicino a `1.0` di `A` | $0.85\times - 1.35\times$ su View-Graphs (Franz et al., 1998; ADR 009) |
| **Verified Loop Closure Precision** | $\ge 80.0\%$ | `B3 >= B2` | $90-100\%$ precision VPR (Cummins & Newman, 2008; Lowry et al., IEEE T-RO 2016) |
| **Mean Belief Shannon Entropy** $H(\text{Bel}_t)$ | $\le 1.20\text{ bit}$ | `C <= 1.20 bit` | Regime Active Localization (Thrun et al., 2005 Cap. 17; Mor & Indelman, 2023) |
