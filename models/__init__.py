"""Models (run.py --model). The pipelines that train and combine them are in exp/exp_classification.py.

Proposed (MGCSN, Multi-Graph Convolutional Similarity Network; SNFGCN in the original code): SNF of the node embeddings
of the single-graph GCNs (sGCN), then a GCN on the fused graph.
  MGCSN           SNF (mean cross-diffusion, symmetrised mean fusion)
  MGCSN_star      SNF with the SGF-weighted fusion of the diffused graphs
  MGCSN_P         SNF with the SGF-weighted cross-diffusion
  MGCSN_P_star    both
  MGCSN-E2E       one model trained end to end: the graphs' GCN encoders -> GCN on the SNF graph of the raw graphs,
                  with SNF's cross-diffusion step as a loss on the encoders' similarity networks (models/mgcsn-e2e.py)
Comparison models:
  sGCN            GCN on one graph (--graph 1, 2, 3)
  iGCN            GCN on the SGF-weighted sum of the graphs
  eGCN            ensemble: mean of the sGCN scores of the graphs
  HAN             heterogeneous graph attention network (node- and semantic-level attention; models/han.py)
  LP              label propagation on the mean of the graphs (models/propagation.py)
  SGF             label propagation on the SGF-weighted sum of the graphs (the graph of iGCN)
  SNF             label propagation on the SNF-fused raw graphs (no GCN embeddings)
"""
import importlib.util
import os

PROPOSED = ["MGCSN", "MGCSN_star", "MGCSN_P", "MGCSN_P_star"]
E2E = ["MGCSN-E2E"]
GCN_BASELINES = ["sGCN", "iGCN", "eGCN", "HAN"]
LP_BASELINES = ["LP", "SGF", "SNF"]
MODELS = PROPOSED + E2E + GCN_BASELINES + LP_BASELINES

# SNF options (models/fusion.snf) of the proposed models: (SGF-weighted cross-diffusion, SGF-weighted fusion)
SNF_VARIANTS = {"MGCSN": (False, False), "MGCSN_star": (False, True),
                "MGCSN_P": (True, False), "MGCSN_P_star": (True, True)}


def load_mgcsn_e2e():
    """the MGCSNE2E class of models/mgcsn-e2e.py (a hyphenated file name, so not importable with import)"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mgcsn-e2e.py")
    spec = importlib.util.spec_from_file_location("models.mgcsn_e2e", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MGCSNE2E
