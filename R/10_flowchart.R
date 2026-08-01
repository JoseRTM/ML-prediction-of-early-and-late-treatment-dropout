
library(DiagrammeR); library(DiagrammeRsvg); library(rsvg)

dot_code <- '
digraph methodology {

  graph [
    layout   = dot,
    rankdir  = TB,
    fontname = "Helvetica Neue",
    nodesep  = 0.45,
    ranksep  = 0.55,
    bgcolor  = white,
    pad      = 0.4
  ]

  node [
    fontname = "Helvetica Neue",
    shape    = box,
    style    = "filled,rounded",
    penwidth = 1.3,
    margin   = "0.25,0.16"
  ]

  edge [
    fontname  = "Helvetica Neue",
    fontsize  = 9,
    penwidth  = 1.5,
    color     = "#555555",
    arrowsize = 0.8
  ]

  // ══════════════════════════════════════════════════════
  //  PHASE I — DATA CURATION
  // ══════════════════════════════════════════════════════

  subgraph cluster_data {
    label     = "I.  DATA CURATION"
    labeljust = "l"
    style     = "filled,rounded"
    fillcolor = "#eef4fb"
    color     = "#7aa8cc"
    fontname  = "Helvetica Neue Bold"
    fontsize  = 11
    penwidth  = 1.8

    DATA [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="10.5">Chilean National Drug Treatment Registry</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9" COLOR="#444444">SENDA · 2010–2024 · Multi-site longitudinal records<BR/>162,897 episodes  ·  121,299 patients</FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#f2f2f2",
      color     = "#888888",
      penwidth  = 1.4
    ]

    COHORT [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="10.5">Cohort Definition &amp; Feature Engineering</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">
          Outcome: 3-class treatment compliance<BR/>
          Completion  ·  Early dropout  ·  Late dropout<BR/>
          32 predictors<BR/>
          <B>124,213 episodes  ·  99,048 patients</B>
        </FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#dde8f7",
      color     = "#4a80b5",
      penwidth  = 1.5
    ]

    SPLIT [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="10.5">Patient-Level Train–Test Partition  (70 / 30)</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">
          Grouped by patient ID — prevents same-patient contamination<BR/>
          Evaluation set sealed until final assessment
        </FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#c8dcf0",
      color     = "#2a60a0",
      penwidth  = 1.6
    ]

    TRAIN [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="4">
        <TR><TD ALIGN="CENTER"><B>Development Set</B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">86,993 episodes  ·  69,332 patients</FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#b8d4ed",
      color     = "#0072B2",
      penwidth  = 2.0
    ]

    TEST [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="4">
        <TR><TD ALIGN="CENTER"><B>Evaluation Set  (sealed)</B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">37,220 episodes  ·  29,716 patients</FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#fde8c8",
      color     = "#E69F00",
      penwidth  = 2.0
    ]

    {rank = same; TRAIN; TEST}
  }


  // ══════════════════════════════════════════════════════
  //  PHASE II — MODEL DEVELOPMENT
  // ══════════════════════════════════════════════════════

  subgraph cluster_dev {
    label     = "II.  MODEL DEVELOPMENT"
    labeljust = "l"
    style     = "filled,rounded"
    fillcolor = "#edf7ee"
    color     = "#72a87a"
    fontname  = "Helvetica Neue Bold"
    fontsize  = 11
    penwidth  = 1.8

    BENCH [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="10.5">Comparative Algorithm Benchmark</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">
          4 algorithms  ×  5-fold grouped cross-validation (by patient)<BR/>
          XGBoost  ·  Random Forest  ·  Logistic Regression  ·  CatBoost<BR/>
          Identical predictors  ·  identical resampling  ·  identical CV folds<BR/>
          Primary metric: Hand-Till ROC-AUC (multiclass)
        </FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#d8f0d8",
      color     = "#3a8a4a",
      penwidth  = 1.5
    ]

    BEST [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B>XGBoost  —  Best-performing algorithm</B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">Mean cross-validated ROC-AUC = 0.715</FONT></TD></TR>
      </TABLE>>,
      shape     = diamond,
      fillcolor = "#c0e8c0",
      color     = "#1a7a4a",
      penwidth  = 1.8
    ]

    TUNE [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="10.5">Gaussian-process Bayesian Optimization</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">
          6 parameters: trees, depth, learn_rate, min_n, sample_size, &#947;<BR/>
          10 Latin Hypercube init.  +  up to 40 adaptive iterations
        </FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#b8e0b8",
      color     = "#1a7a4a",
      penwidth  = 1.6
    ]

    FINAL [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="4">
        <TR><TD ALIGN="CENTER"><B>Locked Final Model</B></TD></TR>
      </TABLE>>,
      fillcolor = "#90cc90",
      color     = "#145a34",
      penwidth  = 2.2
    ]
  }


  // ══════════════════════════════════════════════════════
  //  PHASE III — EVALUATION & INTERPRETATION
  // ══════════════════════════════════════════════════════

  subgraph cluster_eval {
    label     = "III.  EVALUATION & INTERPRETATION"
    labeljust = "l"
    style     = "filled,rounded"
    fillcolor = "#f3eef8"
    color     = "#9070b0"
    fontname  = "Helvetica Neue Bold"
    fontsize  = 11
    penwidth  = 1.8

    VALID [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="11">Final Evaluation on Held-Out Test Set</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">
          Performance metrics  ·  Calibration curves  ·  Brier score<BR/>
          Cluster bootstrap 95% CI (B = 2,000, resampled by patient)<BR/>
          <B>ROC-AUC 0.727  ·  Balanced Acc 0.639  ·  Macro F1 0.515</B><BR/>
          <I>Performance reported once  ·  no model updating</I>
        </FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#d8c8f4",
      color     = "#4a20a0",
      penwidth  = 2.4
    ]

    INTERP [
      label     = <<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="2" CELLPADDING="3">
        <TR><TD ALIGN="CENTER"><B><FONT POINT-SIZE="10.5">Model Explainability</FONT></B></TD></TR>
        <TR><TD ALIGN="CENTER"><FONT POINT-SIZE="9">
          TreeSHAP (exact)  ·  n = 86,993<BR/>
          Global importance  ·  Class-specific importance<BR/>
          Dependence plots for top predictors
        </FONT></TD></TR>
      </TABLE>>,
      fillcolor = "#e8e0f4",
      color     = "#8060c0",
      penwidth  = 1.4
    ]

    {rank = same; VALID; INTERP}
  }

  // ══════════════════════════════════════════════════════
  //  EDGES
  // ══════════════════════════════════════════════════════

  // Main pipeline
  DATA   -> COHORT [penwidth = 1.8]
  COHORT -> SPLIT  [penwidth = 1.8]
  SPLIT  -> TRAIN  [label = "70%", fontsize = 9, penwidth = 1.8]
  SPLIT  -> TEST   [label = "30%", fontsize = 9, penwidth = 1.8, style = dashed, color = "#E69F00"]
  TRAIN  -> BENCH  [penwidth = 1.8]
  BENCH  -> BEST   [penwidth = 1.8]
  BEST   -> TUNE   [penwidth = 1.8]
  TUNE   -> FINAL  [penwidth = 2.2]
  FINAL  -> VALID  [penwidth = 2.2]
  FINAL  -> INTERP [penwidth = 1.4, style = dashed, color = "#8060c0"]
  TEST   -> VALID  [penwidth = 1.6, style = dashed, color = "#E69F00", constraint = false]
}
'

g <- grViz(dot_code)
svg_content <- export_svg(g)
tmp_svg     <- tempfile(fileext = ".svg")
writeLines(svg_content, tmp_svg)
rsvg_png(tmp_svg, file = "outputs/figures/fig0_flowchart.png", width = 3200)
cat("Saved: outputs/figures/fig0_flowchart.png\n")
cat(sprintf("Size : %.0f KB\n", file.info("outputs/figures/fig0_flowchart.png")$size / 1024))
