# Benchmarking Framework — Architecture Diagram

```mermaid
flowchart TD
    subgraph CONFIG["⚙️ Configuration Layer"]
        C1[dataset.yaml\nadult · compas · german\nlending · heloc · diabetes]
        C2[model.yaml\nMLP: 20 ReLU · sigmoid]
        C3[cf_method.yaml\ndice · nice · moc · lore]
        C4[experiment.yaml\npool · perturbation · robustness]
    end

    subgraph STAGE1["① Data Preparation"]
        D1[Load Dataset\nauto-download + clean]
        D2[PYTDataset\nMinMaxScaler + OHE\n80/20 stratified split]
        D3[Transformer\nencode / inverse-transform]
        D1 --> D2 --> D3
    end

    subgraph STAGE2["② Model Training"]
        M1{checkpoint\nexists?}
        M2[Train MLP\nBCELoss · Adam\n50 epochs]
        M3[Load from\nresults/models/]
        M1 -- yes --> M3
        M1 -- no --> M2
        M2 --> M4[Trained MLP\nshared across σ levels]
        M3 --> M4
    end

    subgraph STAGE3["③ CF Method Instantiation"]
        CF1[create_method\nregistry lookup]
        CF2[DiCE\ngradient opt.\nprox=0.5 div=1.0]
        CF3[NICE\nnearest instance\nsparsity · HEOM]
        CF4[MOC\nNSGA-II\npop=20 gen=175]
        CF5[LORE\nlocal DT surrogate\n1000 instances]
        CF1 --> CF2 & CF3 & CF4 & CF5
    end

    subgraph STAGE4["④ Original Pool Construction\nn queries × R=50 runs × N=5 CFs"]
        P1[CFPoolBuilder\nR independent runs]
        P2[Deduplicator\nexact-value hashing]
        P3[CSV Persistence\noriginal_cfs.csv\noriginal_queries.csv]
        P4[(Pool\nDiCE: ~50 unique\nNICE: ~10\nMOC: ~2300\nLORE: ~415)]
        P1 --> P2 --> P3 --> P4
        P1 -. reuse? .-> P3
    end

    subgraph STAGE5["⑤ Stochastic Perturbation   σ ∈ {0.03, 0.05, 0.07}   M copies per query"]
        PP1[Perturb n queries\n× M times per σ]
        PP2[Continuous:\nN~0,σ² clamped to 0,1]
        PP3[Categorical:\nUniform Vⱼ w.p. σ]
        PP4[Build perturbed pool\nper query per perturbation]
        PP1 --> PP2 & PP3 --> PP4
    end

    subgraph STAGE6["⑥ Robustness Evaluation"]
        R1[Greedy NN Matching\nL2 across pool pairs]
        R2[Geometric Instability f₂\nmean ‖x′ − x̃′‖₂ over M]
        R3[Intervention Instability f₃\nmean Jaccard distance\nof feature-change sets over M]
        R4[Objective Vector\nf₁ proximity · f₂ · f₃\nper candidate]
        R1 --> R2 & R3 --> R4
    end

    subgraph STAGE7["⑦ Pareto Front Extraction & Selection"]
        S1[Pareto Front\nnon-dominated in f₁,f₂,f₃\nO~n²]
        S2[Min-Proximity]
        S3[Equal-Weight\nScalarisation]
        S4[Prox-Heavy\nScalarisation]
        S5[Pareto-Knee\nclosest to ideal 0,0,0]
        S6[Pareto-Lex\nrobustness-first f₂→f₃→f₁]
        S1 --> S2 & S3 & S4 & S5 & S6
    end

    subgraph STAGE8["⑧ Aggregation & Reporting"]
        A1[ResultsAggregator\nby-σ · by-dataset rollups]
        A2[StabilityCurveBuilder\ntrapezoidal AUC]
        A3[Figures\nstability profiles\nPareto fronts\nwin-rate bars]
        A4[Tables\nper-method · per-dataset\nselection comparison]
        A1 --> A2 --> A3 & A4
    end

    CONFIG --> STAGE1
    STAGE1 --> STAGE2
    STAGE2 --> STAGE3
    STAGE3 --> STAGE4
    STAGE4 --> STAGE5
    P4 --> STAGE6
    PP4 --> STAGE6
    STAGE6 --> STAGE7
    STAGE7 --> STAGE8

    style CONFIG fill:#f0f4ff,stroke:#6b7fee
    style STAGE1 fill:#f0fff4,stroke:#38a169
    style STAGE2 fill:#fffbf0,stroke:#d69e2e
    style STAGE3 fill:#fff0f5,stroke:#e75480
    style STAGE4 fill:#f0fbff,stroke:#2b8ac4
    style STAGE5 fill:#fdf0ff,stroke:#9b59b6
    style STAGE6 fill:#fff5f0,stroke:#e67e22
    style STAGE7 fill:#f0f9ff,stroke:#0ea5e9
    style STAGE8 fill:#f5fff0,stroke:#27ae60
```
