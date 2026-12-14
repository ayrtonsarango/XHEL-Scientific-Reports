from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from emoclin.clinical.contract import SEMEVAL_NATIVE_LABELS
from emoclin.features.nrc import EMO_COLS, TOKEN_RE, NRCLexicon, _normalize_token
from emoclin.pivot.nrc_evidence import NRC_SIGNAL_NAMES, build_nrc_evidence_bundle
from emoclin.pivot.runner import summarize_metrics

SEMEVAL_LABELS: list[str] = list(SEMEVAL_NATIVE_LABELS)
POSITIVE_EMOTIONS: tuple[str, ...] = ("joy", "love", "optimism", "trust", "anticipation")
NEGATIVE_EMOTIONS: tuple[str, ...] = ("anger", "disgust", "fear", "pessimism", "sadness")

NOISE_COLLISIONS: set[str] = {
    "que", "con", "si", "cuando", "hecho", "el", "la", "los", "las",
    "un", "una", "unos", "unas", "de", "del", "a", "al", "en", "y",
    "o", "u", "e", "pero", "porque", "pues", "como", "donde", "por",
    "para", "me", "te", "se", "nos", "lo", "le", "les", "yo", "tu",
    "su", "mi", "es", "son", "era", "fue", "ha", "he", "han", "hay",
}

NEGATORS: set[str] = {
    "no", "ni", "nunca", "jamas", "tampoco", "sin", "nada", "nadie",
    "ningun", "ninguno", "ninguna",
}
FP_PRON: set[str] = {"yo", "me", "mi", "conmigo", "nosotros", "nos"}
SP_PRON: set[str] = {"tu", "te", "ti", "usted", "ustedes", "vosotros", "os", "contigo"}
BOOSTERS: set[str] = {
    "muy", "super", "demasiado", "bastante", "tan", "tanto",
    "totalmente", "extremadamente", "recontra", "full",
}
EMOJI_TOK_RE = re.compile(
    r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9_]+|[!¿?]+|[^\w\s.,:;\"'()\[\]{}/\\\-]"
)
EMOJI_CHAR_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF❤️😭😂😡😢😍🤗👍💔😁😆]"
)

DEFAULT_LEXICON_PATH = Path("emoclin/data/resources/lexicons/2022_Spanish-NRC-EmoLex.txt")
DEFAULT_SEMEVAL_DIR = Path("emoclin/data/pivot/processed/semeval2018_es")


def load_semeval_splits(
    data_dir: Path = DEFAULT_SEMEVAL_DIR,
) -> tuple[list[str], tuple[list[str], list[str], list[str]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load strict SemEval-2018 ES train/dev/test splits without mixing."""
    labels = list(SEMEVAL_LABELS)
    tr_df = pd.read_csv(data_dir / "train.csv")
    va_df = pd.read_csv(data_dir / "dev.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    return (
        labels,
        (
            tr_df["text"].fillna("").astype(str).tolist(),
            va_df["text"].fillna("").astype(str).tolist(),
            te_df["text"].fillna("").astype(str).tolist(),
        ),
        (
            tr_df[labels].to_numpy(dtype=np.float32),
            va_df[labels].to_numpy(dtype=np.float32),
            te_df[labels].to_numpy(dtype=np.float32),
        ),
    )


def load_pruned_nrc_lexicon(lexicon_path: Path = DEFAULT_LEXICON_PATH) -> tuple[NRCLexicon, dict[str, int]]:
    """Load 2022 Spanish NRC EmoLex and remove collision stopwords."""
    lex_raw = NRCLexicon.from_2022_tsv(lexicon_path)
    removed = sorted(w for w in lex_raw.word_to_vec if w in NOISE_COLLISIONS)
    lex_pruned = NRCLexicon(
        word_to_vec={w: v for w, v in lex_raw.word_to_vec.items() if w not in NOISE_COLLISIONS}
    )
    stats = {
        "raw_active_unigrams": len(lex_raw.word_to_vec),
        "removed_collisions": len(removed),
        "pruned_active_unigrams": len(lex_pruned.word_to_vec),
    }
    return lex_pruned, stats


def rich_preprocess(text: str) -> str:
    """Normalize tokens, preserve punctuation/emojis, and add NEG_ tags in a 3-token window."""
    raw_toks = EMOJI_TOK_RE.findall(str(text))
    out: list[str] = []
    nw = 0
    for rt in raw_toks:
        nt = _normalize_token(rt)
        tok = nt if nt else rt
        out.append(tok)
        if nt in NEGATORS:
            nw = 3
        elif nw > 0 and nt:
            out.append("NEG_" + nt)
            nw -= 1
    return " ".join(out)


def extract_psych_nrc(texts: list[str], lex: NRCLexicon) -> np.ndarray:
    """Extract 57-dim NRC + negation-window + psycholinguistic surface cue matrix."""
    base = build_nrc_evidence_bundle(texts, lex).features
    extra = np.zeros((len(texts), 24), dtype=np.float32)
    w2v = lex.word_to_vec
    for i, t in enumerate(texts):
        toks = [_normalize_token(m.group(0)) for m in TOKEN_RE.finditer(t)]
        toks = [x for x in toks if x]
        neg_win = 0
        neg_emo = np.zeros(10, dtype=np.float32)
        n_neg = 0
        n_fp = 0
        n_sp = 0
        n_boost = 0
        for w in toks:
            if w in NEGATORS:
                n_neg += 1
                neg_win = 3
                continue
            if w in FP_PRON:
                n_fp += 1
            if w in SP_PRON:
                n_sp += 1
            if w in BOOSTERS:
                n_boost += 1
            vec = w2v.get(w)
            if vec is not None and neg_win > 0:
                neg_emo += vec
            if neg_win > 0:
                neg_win -= 1
        emojis = EMOJI_CHAR_RE.findall(t)
        extra[i, :10] = np.log1p(neg_emo)
        extra[i, 10] = np.log1p(n_neg)
        extra[i, 11] = np.log1p(t.count("!"))
        extra[i, 12] = np.log1p(t.count("?"))
        extra[i, 13] = 1.0 if "..." in t else 0.0
        letters = [c for c in t if c.isalpha()]
        extra[i, 14] = sum(c.isupper() for c in letters) / max(1, len(letters))
        extra[i, 15] = np.log1p(len(toks))
        extra[i, 16] = float(bool(re.search(r"(.)\1\1", t.lower())))
        extra[i, 17] = float(base[i, 30] > 0)
        extra[i, 18] = np.log1p(n_fp)
        extra[i, 19] = np.log1p(n_sp)
        extra[i, 20] = np.log1p(n_boost)
        extra[i, 21] = np.log1p(len(emojis))
        extra[i, 22] = float(len(emojis) > 0)
        extra[i, 23] = float("@" in t)
    return np.hstack([base, extra]).astype(np.float32)


def extract_psych_nrc_audit(
    texts: list[str], lex: NRCLexicon
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute 57-dim PsychNRC features alongside deterministic NRC & negation audit traces."""
    bundle = build_nrc_evidence_bundle(texts, lex)
    feats = extract_psych_nrc(texts, lex)
    w2v = lex.word_to_vec
    emo_index = {name: idx for idx, name in enumerate(EMO_COLS)}
    audit_rows: list[dict[str, Any]] = []

    for i, t in enumerate(texts):
        toks = [_normalize_token(m.group(0)) for m in TOKEN_RE.finditer(t)]
        toks = [x for x in toks if x]
        neg_win = 0
        neg_hits: list[dict[str, Any]] = []
        n_neg = 0
        n_fp = 0
        n_sp = 0
        n_boost = 0
        active_neg_words: list[str] = []
        for w in toks:
            if w in NEGATORS:
                n_neg += 1
                neg_win = 3
                active_neg_words.append(w)
                continue
            if w in FP_PRON:
                n_fp += 1
            if w in SP_PRON:
                n_sp += 1
            if w in BOOSTERS:
                n_boost += 1
            vec = w2v.get(w)
            if vec is not None and neg_win > 0:
                sigs = [sig for sig in NRC_SIGNAL_NAMES if vec[emo_index[sig]] > 0]
                if sigs:
                    neg_hits.append({"token": f"NEG_{w}", "signals": sigs})
            if neg_win > 0:
                neg_win -= 1
        audit_rows.append(
            {
                "n_valid_tokens": int(bundle.rows[i]["n_valid_tokens"]),
                "n_hits": int(bundle.rows[i]["n_hits"]),
                "coverage": float(bundle.rows[i]["coverage"]),
                "top_hits": bundle.rows[i]["top_hits"],
                "hit_trace_json": bundle.rows[i]["hit_trace_json"],
                "negation_count": int(n_neg),
                "negators_found": ";".join(active_neg_words),
                "negated_nrc_hits": ";".join(h["token"] for h in neg_hits),
                "negated_nrc_trace_json": json.dumps(neg_hits, ensure_ascii=True),
                "fp_pron_count": int(n_fp),
                "sp_pron_count": int(n_sp),
                "booster_count": int(n_boost),
                "has_any_nrc": int(feats[i, 50] > 0),
            }
        )
    return feats, bundle.rows, audit_rows


def extract_gate_cues(r_matrix: np.ndarray) -> np.ndarray:
    """Compute bounded 3-dim evidence cues [coverage, clip(log1p(hits)/3), has_any]."""
    return np.hstack(
        [
            np.clip(r_matrix[:, 30:31], 0.0, 1.0),
            np.clip(np.log1p(r_matrix[:, 31:32]) / 3.0, 0.0, 1.0),
            r_matrix[:, 50:51],
        ]
    ).astype(np.float32)


def _nb_ratio(Xp: csr_matrix, y_col: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    p = alpha + np.asarray(Xp[y_col == 1].sum(axis=0)).ravel()
    q = alpha + np.asarray(Xp[y_col == 0].sum(axis=0)).ravel()
    return np.log((p / p.sum()) / (q / q.sum()))


@dataclass
class LexProDualBundle:
    """Train-fitted lexical branch artifacts (TF-IDF + NB-LR + PsychNRC57 scalers)."""

    labels: list[str]
    word_vec: TfidfVectorizer
    char_vec: TfidfVectorizer
    r_scaler: StandardScaler
    lr_models: list[LogisticRegression]
    nb_ratios: list[np.ndarray]
    nb_models: list[LogisticRegression]
    lexicon_stats: dict[str, int]

    @classmethod
    def fit(
        cls,
        train_texts: list[str],
        y_train: np.ndarray,
        labels: list[str],
        lex_pruned: NRCLexicon,
        lexicon_stats: dict[str, int],
    ) -> LexProDualBundle:
        r_tr = extract_psych_nrc(train_texts, lex_pruned)
        tr_p = [rich_preprocess(t) for t in train_texts]

        vw = TfidfVectorizer(
            token_pattern=r"\S+",
            ngram_range=(1, 3),
            min_df=2,
            sublinear_tf=True,
            max_features=50000,
        ).fit(tr_p)
        vc = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 6),
            min_df=3,
            sublinear_tf=True,
            max_features=65000,
        ).fit(train_texts)

        sc = StandardScaler().fit(r_tr)
        xp_tr = hstack([vw.transform(tr_p), vc.transform(train_texts)]).tocsr()
        r_scaled = csr_matrix(sc.transform(r_tr) * 0.15)
        x_tr_lr = hstack([xp_tr, r_scaled]).tocsr()

        lr_models: list[LogisticRegression] = []
        nb_ratios: list[np.ndarray] = []
        nb_models: list[LogisticRegression] = []
        for j in range(len(labels)):
            c_lr = LogisticRegression(C=6.0, max_iter=1000).fit(x_tr_lr, y_train[:, j])
            lr_models.append(c_lr)
            r_vec = _nb_ratio(xp_tr, y_train[:, j])
            c_nb = LogisticRegression(C=3.0, max_iter=1000).fit(
                hstack([xp_tr.multiply(r_vec), r_scaled]).tocsr(), y_train[:, j]
            )
            nb_ratios.append(r_vec)
            nb_models.append(c_nb)

        return cls(
            labels=labels,
            word_vec=vw,
            char_vec=vc,
            r_scaler=sc,
            lr_models=lr_models,
            nb_ratios=nb_ratios,
            nb_models=nb_models,
            lexicon_stats=lexicon_stats,
        )

    def transform(
        self, texts: list[str], lex_pruned: NRCLexicon, *, with_audit: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]] | None]:
        if with_audit:
            r_mat, _, audit_rows = extract_psych_nrc_audit(texts, lex_pruned)
        else:
            r_mat = extract_psych_nrc(texts, lex_pruned)
            audit_rows = None
        proc = [rich_preprocess(t) for t in texts]
        xp = hstack([self.word_vec.transform(proc), self.char_vec.transform(texts)]).tocsr()
        r_scaled = csr_matrix(self.r_scaler.transform(r_mat) * 0.15)
        x_lr = hstack([xp, r_scaled]).tocsr()

        lr_logits = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        nb_logits = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        for j in range(len(self.labels)):
            lr_logits[:, j] = self.lr_models[j].decision_function(x_lr)
            x_nb = hstack([xp.multiply(self.nb_ratios[j]), r_scaled]).tocsr()
            nb_logits[:, j] = self.nb_models[j].decision_function(x_nb)
        return lr_logits, nb_logits, r_mat, audit_rows

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> LexProDualBundle:
        return joblib.load(path)


def build_lexpro_oof(
    train_texts: list[str],
    y_train: np.ndarray,
    labels: list[str],
    lex_pruned: NRCLexicon,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free 5-fold OOF LR/NB lexical logits on train.csv only."""
    r_tr = extract_psych_nrc(train_texts, lex_pruned)
    tr_p = [rich_preprocess(t) for t in train_texts]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    lr_oof = np.zeros_like(y_train, dtype=np.float32)
    nb_oof = np.zeros_like(y_train, dtype=np.float32)

    for ti, vi in kf.split(train_texts):
        tp_fit = [tr_p[i] for i in ti]
        to_fit = [train_texts[i] for i in ti]
        tp_val = [tr_p[i] for i in vi]
        to_val = [train_texts[i] for i in vi]
        vw = TfidfVectorizer(
            token_pattern=r"\S+",
            ngram_range=(1, 3),
            min_df=2,
            sublinear_tf=True,
            max_features=50000,
        ).fit(tp_fit)
        vc = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 6),
            min_df=3,
            sublinear_tf=True,
            max_features=65000,
        ).fit(to_fit)
        xp1 = hstack([vw.transform(tp_fit), vc.transform(to_fit)]).tocsr()
        xp2 = hstack([vw.transform(tp_val), vc.transform(to_val)]).tocsr()
        sc = StandardScaler().fit(r_tr[ti])
        r1 = csr_matrix(sc.transform(r_tr[ti]) * 0.15)
        r2 = csr_matrix(sc.transform(r_tr[vi]) * 0.15)
        x1_lr = hstack([xp1, r1]).tocsr()
        x2_lr = hstack([xp2, r2]).tocsr()
        for j in range(len(labels)):
            c_lr = LogisticRegression(C=6.0, max_iter=600).fit(x1_lr, y_train[ti, j])
            lr_oof[vi, j] = c_lr.decision_function(x2_lr)
            r_vec = _nb_ratio(xp1, y_train[ti, j])
            c_nb = LogisticRegression(C=3.0, max_iter=600).fit(
                hstack([xp1.multiply(r_vec), r1]).tocsr(), y_train[ti, j]
            )
            nb_oof[vi, j] = c_nb.decision_function(hstack([xp2.multiply(r_vec), r2]).tocsr())

    return lr_oof, nb_oof, r_tr


class MeanCLSEncoder(nn.Module):
    """Concatenated [CLS; MaskedMean] pooling over RigoBERTa-2.0 (2*d = 2048)."""

    def __init__(self, hf_encoder: Any) -> None:
        super().__init__()
        self.backbone = hf_encoder.backbone
        self.tokenizer = hf_encoder.tokenizer
        self.hidden_dim = int(hf_encoder.output_dim)
        self.output_dim = 2 * self.hidden_dim

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        h = out.last_hidden_state
        cls_h = h[:, 0, :]
        mask = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        mean_h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return torch.cat([cls_h, mean_h], dim=-1)


class Stage1SemanticModel(nn.Module):
    """Stage-1 contextual semantic backbone ([CLS; MeanPool] + dropout + linear head)."""

    def __init__(self, encoder: MeanCLSEncoder, out_dim: int = 11) -> None:
        super().__init__()
        self.encoder = encoder
        self.text_head = nn.Sequential(nn.Dropout(0.10), nn.Linear(encoder.output_dim, out_dim))

    def forward(self, tb: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.text_head(self.encoder(tb))


class HybridCenteredBoundary(nn.Module):
    """Stage-2 boundary-aware Gaussian envelope fusion head (XHEL)."""

    def __init__(
        self,
        nrc_dim: int = 57,
        out_dim: int = 11,
        sigma: float = 2.0,
        max_lam: float = 0.45,
        alpha_convex: float = 0.42,
    ) -> None:
        super().__init__()
        self.sigma = sigma
        self.max_lam = max_lam
        self.alpha_convex = alpha_convex
        self.out_dim = out_dim
        self.lex_mlp = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(2 * out_dim + nrc_dim, 96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, out_dim),
        )
        self.w_lr = nn.Parameter(torch.full((out_dim,), 0.60))
        self.w_nb = nn.Parameter(torch.full((out_dim,), 0.40))
        self.lex_bias = nn.Parameter(torch.zeros(out_dim))
        self.mlp_scale = nn.Parameter(torch.full((out_dim,), 0.25))
        self.gate_w = nn.Parameter(torch.zeros(out_dim, 6))
        self.gate_b = nn.Parameter(torch.full((out_dim,), -0.5))

    def forward_lex(self, lr_x: torch.Tensor, nb_x: torch.Tensor, nrc_x: torch.Tensor) -> torch.Tensor:
        zc = self.lex_mlp(torch.cat([lr_x, nb_x, nrc_x], dim=-1))
        return (
            self.w_lr.unsqueeze(0) * lr_x
            + self.w_nb.unsqueeze(0) * nb_x
            + self.lex_bias.unsqueeze(0)
            + self.mlp_scale.unsqueeze(0) * zc
        )

    def forward_decomposed(
        self,
        zt: torch.Tensor,
        lr_x: torch.Tensor,
        nb_x: torch.Tensor,
        nrc_x: torch.Tensor,
        cues: torch.Tensor,
        zl_mean: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zl = self.forward_lex(lr_x, nb_x, nrc_x)
        u_t = -zt.abs() / 3.0
        c_l = zl.detach().abs() / 3.0
        agr = torch.tanh(zt) * torch.tanh(zl.detach())
        g_in = torch.stack(
            [
                u_t,
                c_l,
                agr,
                cues[:, 0:1].expand(-1, self.out_dim),
                cues[:, 1:2].expand(-1, self.out_dim),
                cues[:, 2:3].expand(-1, self.out_dim),
            ],
            dim=-1,
        )
        lg = (g_in * self.gate_w.unsqueeze(0)).sum(dim=-1) + self.gate_b.unsqueeze(0)
        env = torch.exp(-0.5 * (zt / self.sigma).pow(2)) if self.sigma > 0 else 1.0
        lam = self.max_lam * env * torch.sigmoid(lg)
        delta = (1.0 - self.alpha_convex) * (zl - zl_mean) + self.alpha_convex * (zl - zt)
        zf = zt + lam * delta
        return zl, lam, delta, zf

    def forward(
        self,
        zt: torch.Tensor,
        lr_x: torch.Tensor,
        nb_x: torch.Tensor,
        nrc_x: torch.Tensor,
        cues: torch.Tensor,
        zl_mean: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zl, lam, _, zf = self.forward_decomposed(zt, lr_x, nb_x, nrc_x, cues, zl_mean)
        return zl, lam, zf


def eval_full(
    y_va: np.ndarray,
    y_te: np.ndarray,
    va_logits: np.ndarray,
    te_logits: np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    """Compute fixed-0.5 and validation-tuned metrics + per-label F1s."""
    va_p = 1.0 / (1.0 + np.exp(-va_logits))
    te_p = 1.0 / (1.0 + np.exp(-te_logits))
    m_fix = summarize_metrics(y_te, te_logits, labels, "multi_label")

    grid = np.round(np.arange(0.05, 0.951, 0.025), 3)
    ths: list[float] = []
    for j in range(len(labels)):
        best_th, best_f = 0.5, -1.0
        for th in grid:
            pred = (va_p[:, j] >= th).astype(int)
            tp = np.logical_and(y_va[:, j] == 1, pred == 1).sum()
            fp = np.logical_and(y_va[:, j] == 0, pred == 1).sum()
            fn = np.logical_and(y_va[:, j] == 1, pred == 0).sum()
            f = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            if f >= best_f:
                best_f, best_th = f, float(th)
        ths.append(best_th)
    ths_arr = np.asarray(ths, dtype=np.float32)

    pred_t = (te_p >= ths_arr.reshape(1, -1)).astype(int)
    per_label_tuned: list[dict[str, Any]] = []
    f1s: list[float] = []
    for j, lab in enumerate(labels):
        tp = np.logical_and(y_te[:, j] == 1, pred_t[:, j] == 1).sum()
        fp = np.logical_and(y_te[:, j] == 0, pred_t[:, j] == 1).sum()
        fn = np.logical_and(y_te[:, j] == 1, pred_t[:, j] == 0).sum()
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
        per_label_tuned.append(
            {"label": lab, "threshold": float(ths_arr[j]), "precision": prec, "recall": rec, "f1": f1}
        )

    tp_s = np.logical_and(y_te == 1, pred_t == 1).sum()
    fp_s = np.logical_and(y_te == 0, pred_t == 1).sum()
    fn_s = np.logical_and(y_te == 1, pred_t == 0).sum()

    # Global dev-tuned single threshold
    best_gth, best_gf = 0.5, -1.0
    for th in grid:
        pred = (va_p >= th).astype(int)
        gf_list = []
        for j in range(len(labels)):
            tp = np.logical_and(y_va[:, j] == 1, pred[:, j] == 1).sum()
            fp = np.logical_and(y_va[:, j] == 0, pred[:, j] == 1).sum()
            fn = np.logical_and(y_va[:, j] == 1, pred[:, j] == 0).sum()
            gf_list.append((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
        gf = float(np.mean(gf_list))
        if gf >= best_gf:
            best_gf, best_gth = gf, float(th)
    pred_g = (te_p >= best_gth).astype(int)
    gf1s = []
    for j in range(len(labels)):
        tp = np.logical_and(y_te[:, j] == 1, pred_g[:, j] == 1).sum()
        fp = np.logical_and(y_te[:, j] == 0, pred_g[:, j] == 1).sum()
        fn = np.logical_and(y_te[:, j] == 1, pred_g[:, j] == 0).sum()
        gf1s.append((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
    tp_g = np.logical_and(y_te == 1, pred_g == 1).sum()
    fp_g = np.logical_and(y_te == 0, pred_g == 1).sum()
    fn_g = np.logical_and(y_te == 1, pred_g == 0).sum()

    return {
        "fixM": float(m_fix["macro_f1"]),
        "fixMic": float(m_fix["micro_f1"]),
        "fixSub": float(m_fix["subset_accuracy"]),
        "ece": float(m_fix["mean_binary_ece"]),
        "globM": float(np.mean(gf1s)),
        "globMic": float(2 * tp_g / (2 * tp_g + fp_g + fn_g)),
        "globSub": float((pred_g == y_te).all(axis=1).mean()),
        "globTh": best_gth,
        "tunM": float(np.mean(f1s)),
        "tunMic": float(2 * tp_s / (2 * tp_s + fp_s + fn_s)),
        "tunSub": float((pred_t == y_te).all(axis=1).mean()),
        "ths": ths_arr,
        "pred_fix": (te_p >= 0.5).astype(int),
        "pred_tun": pred_t,
        "per_label_fix": m_fix["per_emotion"],
        "per_label_tun": per_label_tuned,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()
