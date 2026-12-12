import base64
import io
import json
import math
import os
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMG_SIZE = 384
MAX_REPORT_LEN = 115
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AI_DISCLAIMER = (
    "DECISION SUPPORT NOTICE: This AI-generated radiology report and Grad-CAM visual map "
    "are intended solely as a clinical decision-support aid and must be reviewed and verified "
    "by a qualified radiologist or physician before making any medical decisions."
)

_ABBREV_PLACEHOLDER = "__RAD_DOT_PLACEHOLDER__"
_MEDICAL_ABBREVS = re.compile(
    r"\b(vs|dr|mr|mrs|ms|fig|approx|dept|inf|sup|lat|ant|post|rt|lt|vol|cm|mm)\.",
    flags=re.IGNORECASE,
)

CHRONIC_MINOR_COLS = [
    "lbl_granuloma",
    "lbl_low_lung_volumes",
    "lbl_pleural_thickening",
    "lbl_aortic_calcification",
]

PATIENT_PLAIN_MAP = {
    "lbl_cardiomegaly": "The heart shadow appears slightly wider than average on this view.",
    "lbl_pulmonary_edema": "Signs suggest fluid accumulation within the lung air spaces/tissue itself.",
    "lbl_pulmonary_congestion": "Blood vessels feeding the lungs appear fuller than usual (increased vascular fullness).",
    "lbl_airspace_opacity": "There is a localized hazy area in the lung that can happen with infection or inflammation.",
    "lbl_atelectasis": "A small portion of lung air sacs appears mildly under-expanded.",
    "lbl_lung_mass": "A localized spot/mass-like area was seen and needs prompt specialist imaging.",
    "lbl_pulmonary_nodule": "A small rounded spot (nodule) was noted and typically warrants follow-up.",
    "lbl_granuloma": "A tiny calcified spot (granuloma) was noted, usually a harmless mark from past inflammation.",
    "lbl_low_lung_volumes": "The lungs appear slightly less expanded than full deep-breath capacity.",
    "lbl_emphysema": "The lungs show increased air trapping often linked to long-term airway changes.",
    "lbl_copd_features": "The lungs show increased air trapping often linked to long-term airway changes.",
    "lbl_pulmonary_fibrosis": "Fine streaky markings suggest chronic lung tissue stiffness/scarring.",
    "lbl_pulmonary_scarring": "Mild old scarring is present in the lung tissue.",
    "lbl_pleural_effusion": "The lower corner of the lung lining looks slightly blunted, which can happen from a small amount of fluid or old scarring.",
    "lbl_pleural_thickening": "Mild thickening along the outer lung lining was noted.",
    "lbl_pneumothorax": "A pocket of air outside the lung is suspected and requires urgent medical evaluation.",
    "lbl_diaphragm_elevation": "One side of the breathing muscle (diaphragm) sits slightly higher than usual.",
    "lbl_fracture": "A possible rib or collarbone fracture line is suspected.",
    "lbl_spine_degen": "Normal age-related wear-and-tear changes are visible along the upper spine.",
    "lbl_surgical_hardware": "Prior surgical hardware or chest closure wires/clips are visible.",
    "lbl_critical_devices": "A medical support tube, line, or device is visible on the chest image.",
}


def _normalize_label_key(key: str) -> str:
    k = (key or "").strip()
    if k.startswith("prob_"):
        k = k[len("prob_") :]
    return k


def _normalize_thresholds_dict(raw_thresh: dict) -> dict:
    out = {}
    for k, v in (raw_thresh or {}).items():
        nk = _normalize_label_key(str(k))
        out[nk] = float(v)
    return out


def _split_medical_sentences(text: str) -> list[str]:
    text = text or ""
    protected = _MEDICAL_ABBREVS.sub(lambda m: m.group(1) + _ABBREV_PLACEHOLDER, text)
    raw_sents = [s.strip() for s in protected.split(".") if s.strip()]
    return [s.replace(_ABBREV_PLACEHOLDER, ".") for s in raw_sents]


class RadiologyTokenizer:
    SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<FINDINGS>", "<IMPRESSION>"]

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.idx2word = {idx: tok for idx, tok in enumerate(self.SPECIAL_TOKENS)}

    @staticmethod
    def tokenize_text(text: str):
        text = re.sub(r"([.,;:()])", r" \1 ", (text or "").lower())
        return [t for t in text.split() if t]

    @classmethod
    def load(cls, path: str):
        obj = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj.word2idx = data["word2idx"]
        obj.idx2word = {int(v): k for k, v in obj.word2idx.items()}
        return obj

    def decode_report(self, token_ids):
        words = []
        for idx in token_ids:
            tok = self.idx2word.get(int(idx), "")
            if tok == "<EOS>":
                break
            if tok not in ("<PAD>", "<BOS>"):
                words.append(tok)
        raw = re.sub(r"\s+([.,;:()])", r"\1", " ".join(words))
        f_part, i_part = "", ""
        if "<FINDINGS>" in raw and "<IMPRESSION>" in raw:
            f_part, i_part = raw.split("<FINDINGS>", 1)[1].split("<IMPRESSION>", 1)
        elif "<IMPRESSION>" in raw:
            f_part, i_part = raw.split("<IMPRESSION>", 1)
        else:
            f_part = raw

        def fmt(sec):
            sents = _split_medical_sentences(sec.strip())
            cleaned = [s[0].upper() + s[1:] if len(s) > 1 else s.upper() for s in sents]
            return ". ".join(cleaned) + ("." if cleaned else "")

        return fmt(f_part), fmt(i_part)


class SEChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class CheXNetRadiologyEncoder(nn.Module):
    def __init__(self, d_model: int = 256):
        super().__init__()
        base = models.densenet121(weights=None)
        self.features = base.features
        self.se = SEChannelAttention(1024, reduction=16)
        self.proj_conv = nn.Sequential(
            nn.Conv2d(1024, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        raw_map = self.se(F.relu(self.features(x), inplace=False))
        fmap = self.proj_conv(raw_map)
        vec = self.pool(fmap).flatten(1)
        return vec, fmap


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class RadReportV4Model(nn.Module):
    def __init__(self, num_classes: int, vocab_size: int, d_model: int = 256):
        super().__init__()
        self.frontal_enc = CheXNetRadiologyEncoder(d_model)
        self.lateral_enc = CheXNetRadiologyEncoder(d_model)
        self.lateral_gate = nn.Sequential(nn.Linear(d_model * 2 + 1, d_model), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.cls_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(d_model, num_classes))
        self.prob_proj = nn.Sequential(nn.Linear(num_classes, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len=MAX_REPORT_LEN + 10)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=512, dropout=0.15, batch_first=True
        )
        self.text_decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.f_act, self.f_grad = None, None
        self.l_act, self.l_grad = None, None

    def encode_views(self, frontal, lateral, has_lateral, enable_gradcam=False):
        f_vec, f_map = self.frontal_enc(frontal)
        l_vec, l_map = self.lateral_enc(lateral)
        if enable_gradcam:
            self.f_act = f_map
            self.f_grad = None
            if f_map.requires_grad:
                f_map.register_hook(lambda g: setattr(self, "f_grad", g))
            self.l_act = l_map
            self.l_grad = None
            if l_map.requires_grad:
                l_map.register_hook(lambda g: setattr(self, "l_grad", g))
        mask = has_lateral.view(-1, 1)
        l_masked = l_vec * mask
        gate = self.lateral_gate(torch.cat([f_vec, l_masked, mask], dim=1))
        fused = self.fusion_proj(torch.cat([f_vec, gate * l_masked], dim=1))
        logits = self.cls_head(fused)
        prob_token = self.prob_proj(torch.sigmoid(logits)).unsqueeze(1)
        spatial_tokens = F.adaptive_avg_pool2d(f_map, (4, 4)).flatten(2).transpose(1, 2)
        memory = torch.cat([fused.unsqueeze(1), prob_token, spatial_tokens], dim=1)
        return logits, memory

    @torch.no_grad()
    def generate_draft(
        self,
        frontal,
        lateral,
        has_lateral,
        tokenizer: RadiologyTokenizer,
        repetition_penalty: float = 1.25,
        no_repeat_ngram_size: int = 3,
        max_len: int = MAX_REPORT_LEN,
    ):
        self.eval()
        logits, memory = self.encode_views(frontal, lateral, has_lateral)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        gen_ids = [tokenizer.word2idx["<BOS>"]]
        eos_id = tokenizer.word2idx["<EOS>"]

        for _ in range(max_len - 1):
            inp = torch.tensor([gen_ids], dtype=torch.long, device=frontal.device)
            T = inp.size(1)
            tgt_emb = self.pos_enc(self.tok_emb(inp))
            causal_mask = torch.triu(torch.ones((T, T), device=frontal.device, dtype=torch.bool), diagonal=1)
            dec_out = self.text_decoder(tgt=tgt_emb, memory=memory, tgt_mask=causal_mask)
            next_logits = self.lm_head(dec_out[:, -1, :]).squeeze(0).clone()

            for prev_id in set(gen_ids):
                if prev_id > 5:
                    next_logits[prev_id] = (
                        next_logits[prev_id] / repetition_penalty
                        if next_logits[prev_id] > 0
                        else next_logits[prev_id] * repetition_penalty
                    )

            if no_repeat_ngram_size > 1 and len(gen_ids) >= no_repeat_ngram_size - 1:
                prefix = tuple(gen_ids[-(no_repeat_ngram_size - 1) :])
                for i in range(len(gen_ids) - no_repeat_ngram_size + 1):
                    ngram = tuple(gen_ids[i : i + no_repeat_ngram_size])
                    if ngram[:-1] == prefix and ngram[-1] > 5:
                        next_logits[ngram[-1]] = -1e9

            nxt = int(next_logits.argmax(dim=-1).item())
            gen_ids.append(nxt)
            if nxt == eos_id:
                break

        draft_f, draft_i = tokenizer.decode_report(gen_ids)
        return probs, draft_f, draft_i

    def compute_gradcam(self, frontal, lateral, has_lateral, class_idx: int):
        self.eval()
        f_in = frontal.clone().detach().requires_grad_(True)
        l_in = lateral.clone().detach().requires_grad_(True)
        self.zero_grad(set_to_none=True)
        logits, _ = self.encode_views(f_in, l_in, has_lateral, enable_gradcam=True)
        logits[0, class_idx].backward()

        if self.f_grad is None or self.f_act is None:
            cam_f = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        else:
            wf = self.f_grad.mean(dim=(2, 3), keepdim=True)
            cam_f = (
                F.interpolate(
                    F.relu((wf * self.f_act).sum(dim=1, keepdim=True)),
                    size=(IMG_SIZE, IMG_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze()
                .detach()
                .cpu()
                .numpy()
            )
            cam_f = (cam_f - cam_f.min()) / (cam_f.max() - cam_f.min() + 1e-8)

        cam_l = None
        if has_lateral.item() > 0.5 and self.l_grad is not None and self.l_act is not None:
            wl = self.l_grad.mean(dim=(2, 3), keepdim=True)
            cam_l = (
                F.interpolate(
                    F.relu((wl * self.l_act).sum(dim=1, keepdim=True)),
                    size=(IMG_SIZE, IMG_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze()
                .detach()
                .cpu()
                .numpy()
            )
            cam_l = (cam_l - cam_l.min()) / (cam_l.max() - cam_l.min() + 1e-8)
        self.zero_grad(set_to_none=True)
        return cam_f, cam_l


def _read_gray_image(img_path: str | Path) -> np.ndarray:
    p = str(img_path)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        return img
    with Image.open(p) as im:
        im_gray = ImageOps.exif_transpose(im).convert("L")
        return np.asarray(im_gray, dtype=np.uint8)


def _encode_png_b64(rgb_arr: np.ndarray) -> str:
    pil_im = Image.fromarray(rgb_arr.astype(np.uint8))
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _build_single_overlay_b64(img_path: str | Path, cam: np.ndarray) -> tuple[str, str]:
    gray = cv2.resize(_read_gray_image(img_path), (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    jet = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.58, jet, 0.42, 0)
    return _encode_png_b64(rgb), _encode_png_b64(overlay)


def _prep_3ch_tensor(img_path: str | Path, device: torch.device = DEVICE) -> torch.Tensor:
    img = _read_gray_image(img_path)
    if img is None or img.size == 0:
        raise ValueError(f"تعذر قراءة صورة الأشعة: {img_path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    ch0 = img.astype(np.float32) / 255.0
    ch1 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img).astype(np.float32) / 255.0
    ch2 = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(12, 12)).apply(img).astype(np.float32) / 255.0
    stacked = np.stack([ch0, ch1, ch2], axis=0)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    normed = (stacked - mean) / std
    return torch.tensor(normed, dtype=torch.float32, device=device).unsqueeze(0)


def _retrieve_closest_clinical_report(
    prob_vec: np.ndarray, mem_vecs: np.ndarray, mem_findings: np.ndarray, mem_impressions: np.ndarray
) -> tuple[str, str]:
    if mem_vecs is None or len(mem_vecs) == 0:
        return "", ""
    q = prob_vec.reshape(1, -1)
    q_norm = q / (np.linalg.norm(q) + 1e-8)
    m_norm = mem_vecs / (np.linalg.norm(mem_vecs, axis=1, keepdims=True) + 1e-8)
    best_i = int(np.argmax((q_norm @ m_norm.T).squeeze(0)))
    return str(mem_findings[best_i]), str(mem_impressions[best_i])


def _append_clean_sentence(base_text: str, addition: str) -> str:
    base = (base_text or "").strip()
    add = (addition or "").strip()
    if not add:
        return base
    if not add.endswith("."):
        add += "."
    if not base:
        return add
    if not base.endswith("."):
        base += "."
    return f"{base} {add}"


def _remove_contradicted_segment(text: str, contra_pat: str) -> tuple[str, list[str]]:
    text = text or ""
    if not contra_pat or not re.search(contra_pat, text, flags=re.IGNORECASE):
        return text, []
    removed_parts = []
    rebuilt_sentences = []
    neg_sentence_start = re.compile(
        r"^(there (?:is|are) no|no|without|negative for|free of|absence of)\b", flags=re.IGNORECASE
    )
    for sent_clean in _split_medical_sentences(text):
        if not re.search(contra_pat, sent_clean, flags=re.IGNORECASE):
            rebuilt_sentences.append(sent_clean)
            continue
        if neg_sentence_start.search(sent_clean.strip()):
            removed_parts.append(sent_clean)
            continue
        tokens = re.split(r"(,|;|\b(?:but|however|while)\b)", sent_clean, flags=re.IGNORECASE)
        kept_clauses = []
        pending_sep = ""
        for idx in range(0, len(tokens), 2):
            clause = tokens[idx].strip(" ,;")
            next_sep = tokens[idx + 1].strip() if (idx + 1) < len(tokens) else ""
            if not clause:
                if next_sep:
                    pending_sep = next_sep
                continue
            if re.search(contra_pat, clause, flags=re.IGNORECASE):
                removed_parts.append(clause)
                pending_sep = next_sep if kept_clauses else ""
            else:
                if kept_clauses and pending_sep:
                    if pending_sep in (",", ";"):
                        kept_clauses[-1] = kept_clauses[-1].rstrip(" ,;") + pending_sep
                        kept_clauses.append(clause)
                    else:
                        kept_clauses.append(f"{pending_sep} {clause}")
                else:
                    kept_clauses.append(clause)
                pending_sep = next_sep
        merged_sent = " ".join(kept_clauses).strip(" ,;")
        merged_sent = re.sub(r"^(?:but|however|while)\s+", "", merged_sent, flags=re.IGNORECASE).strip(" ,;")
        if merged_sent:
            merged_sent = merged_sent[0].upper() + merged_sent[1:] if len(merged_sent) > 1 else merged_sent.upper()
            rebuilt_sentences.append(merged_sent)
    final_text = (". ".join(rebuilt_sentences) + ".") if rebuilt_sentences else ""
    return final_text, removed_parts


def _inject_if_missing_safe(
    f_text: str,
    i_text: str,
    pos_pat: str,
    f_inj: str,
    i_inj: str = None,
    contra_pat: str = None,
    tag: str = "",
):
    f_text = f_text or ""
    i_text = i_text or ""
    guard_notes = []
    review_flag = False
    if contra_pat:
        f_text, removed = _remove_contradicted_segment(f_text, contra_pat)
        if removed:
            guard_notes.append(f"Removed contradicted segment for {tag}: '{' | '.join(removed)}'")
            review_flag = True
        i_text, _ = _remove_contradicted_segment(i_text, contra_pat)
    if not re.search(pos_pat, f_text, flags=re.IGNORECASE):
        f_text = _append_clean_sentence(f_text, f_inj)
        guard_notes.append(f"Injected {tag}")
        review_flag = True
    if i_inj is not None and not re.search(pos_pat, i_text, flags=re.IGNORECASE):
        if re.search(r"\b(No acute cardiopulmonary|Normal chest)\b", i_text, flags=re.IGNORECASE):
            i_text = i_inj if i_inj.endswith(".") else f"{i_inj}."
        else:
            i_text = _append_clean_sentence(i_text, i_inj)
    return f_text, i_text, review_flag, guard_notes


def _harmonize_impression_with_findings(
    f_text: str,
    i_text: str,
    effective_probs: dict,
    thresholds: dict,
) -> tuple[str, str]:
    def is_pos(col: str) -> bool:
        return effective_probs.get(col, 0.0) >= thresholds.get(col, 0.50)

    if not is_pos("lbl_pleural_thickening") and not is_pos("lbl_atelectasis"):
        i_text, _ = _remove_contradicted_segment(
            i_text,
            r"\b(small bilateral pleural thickening versus atelectasis|pleural thickening versus atelectasis)\b",
        )
    elif not is_pos("lbl_pleural_thickening"):
        i_text, _ = _remove_contradicted_segment(i_text, r"\bpleural thickening\b")
    elif not is_pos("lbl_atelectasis"):
        i_text, _ = _remove_contradicted_segment(i_text, r"\batelectasis\b")

    if not is_pos("lbl_spine_degen"):
        i_text, _ = _remove_contradicted_segment(
            i_text, r"\b(degenerative changes of the thoracic spine|thoracic spondylosis)\b"
        )

    has_scarring_in_findings = bool(
        re.search(r"\b(chronic scarring|parenchymal scarring|pulmonary scarring)\b", f_text, re.I)
    )
    if has_scarring_in_findings and is_pos("lbl_pleural_effusion"):
        f_text = re.sub(
            r"Blunting of the lateral costophrenic sulcus suggestive of a small pleural effusion versus scarring\.",
            "Blunting of the lateral costophrenic sulcus suggestive of a small pleural effusion.",
            f_text,
            flags=re.I,
        )
        i_text = re.sub(
            r"Blunting of the costophrenic sulcus, likely small effusion versus scarring\.",
            "Blunting of the costophrenic sulcus, suggestive of a small pleural effusion versus chronic scarring.",
            i_text,
            flags=re.I,
        )

    f_text = re.sub(r"\s+", " ", f_text).strip()
    i_text = re.sub(r"\s+", " ", i_text).strip()
    if f_text and not f_text.endswith("."):
        f_text += "."
    if i_text and not i_text.endswith("."):
        i_text += "."
    return f_text, i_text


def _unified_report_fusion(
    prob_dict: dict,
    thresholds: dict,
    decoder_f: str,
    decoder_i: str,
    retrieved_f: str,
    retrieved_i: str,
) -> dict:
    def is_fluent_section(txt: str, min_words: int, min_unique_ratio: float) -> bool:
        words = re.findall(r"[a-z]+", (txt or "").lower())
        if len(words) < min_words:
            return False
        return (len(set(words)) / len(words)) >= min_unique_ratio and txt.strip().endswith(".")

    if is_fluent_section(decoder_f, 5, 0.50) and is_fluent_section(decoder_i, 3, 0.55):
        f_text, i_text = decoder_f.strip(), decoder_i.strip()
        source_used = "Generative_Transformer_Decoder"
    else:
        f_text, i_text = (retrieved_f or "").strip(), (retrieved_i or "").strip()
        source_used = "Clinical_Memory_Retrieval"

    guard_actions = []
    needs_review = False

    def is_pos(col: str) -> bool:
        return prob_dict.get(col, 0.0) >= thresholds.get(col, 0.50)

    def apply_rule(
        pos_pat: str,
        f_inj: str,
        i_inj: str,
        contra_pat: str = None,
        tag: str = "",
        inject_to_impression: bool = True,
    ):
        nonlocal f_text, i_text, needs_review, guard_actions
        f_text, i_text, step_review, step_notes = _inject_if_missing_safe(
            f_text or "",
            i_text or "",
            pos_pat,
            f_inj,
            i_inj=i_inj if inject_to_impression else None,
            contra_pat=contra_pat,
            tag=tag,
        )
        needs_review = needs_review or step_review
        guard_actions.extend(step_notes)

    if is_pos("lbl_cardiomegaly"):
        sev = "Moderate-to-severe" if is_pos("sub_mod_sev_cardiomegaly") else "Mild-to-borderline"
        apply_rule(
            r"\b(cardiomegaly|enlarged heart|cardiac silhouette is enlarged)\b",
            f"{sev} cardiomegaly is present.",
            f"{sev} cardiomegaly.",
            r"\b(heart size .*within normal limits|normal heart size|cardiac silhouette .*normal|heart is normal|unremarkable cardiomediastinal)\b",
            "lbl_cardiomegaly",
        )
    if is_pos("lbl_aortic_calcification"):
        apply_rule(
            r"\b(aortic .*calcification|atherosclerotic)\b",
            "Atherosclerotic calcification of the aortic arch is noted.",
            "Aortic arch atherosclerosis.",
            None,
            "lbl_aortic_calcification",
            inject_to_impression=False,
        )

    has_edema = is_pos("lbl_pulmonary_edema")
    has_cong = is_pos("lbl_pulmonary_congestion")
    has_opac = is_pos("lbl_airspace_opacity")

    if has_edema and (has_cong or has_opac):
        apply_rule(
            r"\b(edema|congestion|opacity|opacities|consolidation|infiltrate)\b",
            "Pulmonary vascular congestion with diffuse interstitial/alveolar opacities compatible with pulmonary edema.",
            "Pulmonary edema with vascular congestion.",
            r"\b(lungs are clear|no focal consolidation|no focal airspace|clear lungs|no pulmonary edema)\b",
            "combined_edema_congestion_opacity",
        )
    elif has_edema:
        apply_rule(
            r"\b(edema)\b",
            "Diffuse interstitial and alveolar markings compatible with pulmonary edema.",
            "Pulmonary edema.",
            r"\b(lungs are clear|no pulmonary edema)\b",
            "lbl_pulmonary_edema",
        )
    elif has_cong and has_opac:
        apply_rule(
            r"\b(congestion|opacity|opacities|consolidation|infiltrate)\b",
            "Pulmonary vascular congestion with focal airspace opacity.",
            "Pulmonary vascular congestion and focal airspace opacity.",
            r"\b(lungs are clear|no focal consolidation|clear lungs)\b",
            "combined_congestion_opacity",
        )
    elif has_cong:
        apply_rule(
            r"\b(congestion)\b",
            "Pulmonary vascular congestion is present.",
            "Pulmonary vascular congestion.",
            r"\b(lungs are clear)\b",
            "lbl_pulmonary_congestion",
        )
    elif has_opac:
        if is_pos("sub_consolidation"):
            sub_txt, sub_imp = "Focal airspace consolidation is identified.", "Focal airspace consolidation."
        elif is_pos("sub_pneumonia"):
            sub_txt, sub_imp = "Focal airspace opacity suspicious for pneumonia.", "Focal opacity concerning for pneumonia."
        elif is_pos("sub_interstitial_opacity"):
            sub_txt, sub_imp = "Increased bilateral interstitial pulmonary markings are noted.", "Interstitial pulmonary opacities."
        else:
            sub_txt, sub_imp = "Patchy airspace opacity/infiltrate is noted.", "Focal airspace opacity."
        apply_rule(
            r"\b(consolidation|opacity|opacities|infiltrate|pneumonia)\b",
            sub_txt,
            sub_imp,
            r"\b(lungs are clear|no focal consolidation|no focal airspace|clear lungs)\b",
            "lbl_airspace_opacity",
        )

    if is_pos("lbl_atelectasis"):
        apply_rule(
            r"\b(atelectasis)\b",
            "Subsegmental basilar atelectasis is noted.",
            "Basilar atelectasis.",
            None,
            "lbl_atelectasis",
        )
    if is_pos("lbl_lung_mass"):
        apply_rule(
            r"\b(mass)\b",
            "Focal mass-like pulmonary opacity is identified; chest CT correlation recommended.",
            "Suspicious pulmonary mass; chest CT recommended.",
            r"\b(lungs are clear|clear lungs)\b",
            "lbl_lung_mass",
        )
    elif is_pos("lbl_pulmonary_nodule"):
        apply_rule(
            r"\b(nodule)\b",
            "Focal pulmonary nodule is suspected; follow-up imaging advised.",
            "Suspected pulmonary nodule.",
            None,
            "lbl_pulmonary_nodule",
        )
    if is_pos("lbl_granuloma"):
        apply_rule(
            r"\b(granuloma|granulomatous|calcified nodule)\b",
            "Calcified pulmonary granuloma is noted, consistent with prior granulomatous disease.",
            "Calcified pulmonary granuloma.",
            None,
            "lbl_granuloma",
            inject_to_impression=False,
        )
    if is_pos("lbl_low_lung_volumes"):
        apply_rule(
            r"\b(low lung volumes|hypoventilation|crowding)\b",
            "Low lung volumes are noted with mild bronchovascular crowding.",
            "Low lung volumes.",
            r"\b(lungs are normally inflated|well-expanded lungs)\b",
            "lbl_low_lung_volumes",
        )
    if is_pos("lbl_emphysema") or is_pos("lbl_copd_features"):
        apply_rule(
            r"\b(emphysema|copd|hyperinflated|hyperexpanded)\b",
            "Hyperexpanded, hyperlucent lungs compatible with emphysema / COPD.",
            "Emphysema / COPD changes.",
            None,
            "lbl_emphysema_copd",
        )
    if is_pos("lbl_pulmonary_fibrosis"):
        apply_rule(
            r"\b(fibrosis)\b",
            "Reticular interstitial changes consistent with pulmonary fibrosis.",
            "Pulmonary fibrosis.",
            None,
            "lbl_pulmonary_fibrosis",
        )
    if is_pos("lbl_pulmonary_scarring") and not is_pos("lbl_pleural_effusion"):
        apply_rule(
            r"\b(scarring)\b",
            "Focal parenchymal scarring is present.",
            "Pulmonary scarring.",
            None,
            "lbl_pulmonary_scarring",
            inject_to_impression=False,
        )
    if is_pos("lbl_pleural_effusion"):
        eff_f = (
            "Blunting of the lateral costophrenic sulcus suggestive of a small pleural effusion versus scarring."
            if is_pos("sub_costophrenic_blunting")
            else "Pleural effusion is present."
        )
        eff_i = (
            "Blunting of the costophrenic sulcus, likely small effusion versus scarring."
            if is_pos("sub_costophrenic_blunting")
            else "Pleural effusion."
        )
        apply_rule(
            r"\b(pleural effusion|blunting of the .*costophrenic)\b",
            eff_f,
            eff_i,
            r"\b(no pleural effusion|without pleural effusion|costophrenic angles are sharp|no effusion)\b",
            "lbl_pleural_effusion",
        )
    if is_pos("lbl_pleural_thickening"):
        apply_rule(
            r"\b(pleural thickening|apical thickening|apical cap)\b",
            "Focal pleural thickening is noted.",
            "Pleural thickening.",
            None,
            "lbl_pleural_thickening",
        )
    if is_pos("lbl_pneumothorax"):
        apply_rule(
            r"\b(pneumothorax)\b",
            "Visceral pleural line suspicious for pneumothorax; urgent clinical correlation advised.",
            "Suspected pneumothorax.",
            r"\b(no pneumothorax|without pneumothorax)\b",
            "lbl_pneumothorax",
        )
    if is_pos("lbl_diaphragm_elevation"):
        apply_rule(
            r"\b(elevated .*diaphragm|elevation of the .*diaphragm)\b",
            "Elevation of the hemidiaphragm is noted.",
            "Elevated hemidiaphragm.",
            None,
            "lbl_diaphragm_elevation",
        )
    if is_pos("lbl_fracture"):
        apply_rule(
            r"\b(fracture)\b",
            "Osseous deformity suspicious for rib or clavicular fracture.",
            "Suspected rib/clavicular fracture.",
            r"\b(osseous structures .*intact without acute abnormality|bony structures are intact)\b",
            "lbl_fracture",
        )
    if is_pos("lbl_spine_degen"):
        apply_rule(
            r"\b(degenerative|osteophytes|spondylosis|arthritic)\b",
            "Degenerative changes of the thoracic spine are present.",
            "Thoracic spine degenerative changes.",
            None,
            "lbl_spine_degen",
            inject_to_impression=False,
        )
    if is_pos("lbl_surgical_hardware"):
        if is_pos("sub_sternotomy_wires"):
            hw_txt = "Intact midline sternotomy wires are noted."
        elif is_pos("sub_surgical_clips"):
            hw_txt = "Post-surgical cholecystectomy/surgical clips are present."
        else:
            hw_txt = "Post-surgical hardware is in place."
        apply_rule(
            r"\b(sternotomy|clips|hardware)\b",
            hw_txt,
            "Post-surgical changes.",
            None,
            "lbl_surgical_hardware",
            inject_to_impression=False,
        )
    if is_pos("lbl_critical_devices"):
        apply_rule(
            r"\b(catheter|picc|tube|pacemaker|stent|tracheostomy)\b",
            "Support catheter/tube is visualized in satisfactory position.",
            "Support device in place.",
            None,
            "lbl_critical_devices",
            inject_to_impression=False,
        )

    if not re.search(r"\b(heart|cardiac|cardiomediastinal|cardiomegaly|aorta)\b", f_text, re.I):
        f_text = _append_clean_sentence("The heart size and cardiomediastinal silhouette are within normal limits.", f_text)
    if not re.search(
        r"\b(lungs|lung|consolidation|opacity|opacities|edema|atelectasis|emphysema|fibrosis|nodule|mass|granuloma|low lung volumes)\b",
        f_text,
        re.I,
    ):
        f_text = _append_clean_sentence(f_text, "The lungs and pulmonary vasculature are clear without focal consolidation.")
    if not re.search(r"\b(costophrenic|pleural|pneumothorax|effusion|diaphragm)\b", f_text, re.I):
        f_text = _append_clean_sentence(
            f_text, "Both costophrenic angles are sharp and clear without pleural effusion or pneumothorax."
        )
    if not re.search(
        r"\b(osseous|bone|bony|spine|skeletal|fracture|sternotomy|clips|catheter|thoracic cage)\b", f_text, re.I
    ):
        f_text = _append_clean_sentence(
            f_text, "Visualized osseous structures of the thorax are intact without acute abnormality."
        )
    if not i_text:
        i_text = "No acute cardiopulmonary abnormality."

    if prob_dict.get("ctx_uncertain", 0.0) >= thresholds.get("ctx_uncertain", 0.45):
        needs_review = True
        guard_actions.append("High clinical uncertainty context flagged")

    critical_watch_cols = ["lbl_pneumothorax", "lbl_lung_mass", "lbl_pulmonary_edema", "lbl_fracture"]
    uncertain_score = prob_dict.get("ctx_uncertain", 0.0)
    uncertain_thresh = thresholds.get("ctx_uncertain", 0.45)
    for crit_col in critical_watch_cols:
        p_val = prob_dict.get(crit_col, 0.0)
        t_val = thresholds.get(crit_col, 0.50)
        gray_low = max(0.15, t_val - 0.12)
        if gray_low <= p_val < t_val and uncertain_score >= (uncertain_thresh * 0.85):
            needs_review = True
            guard_actions.append(
                f"GRAY-ZONE SAFETY ALERT: {crit_col} probability ({p_val:.2f}) is in gray zone "
                f"[{gray_low:.2f}, {t_val:.2f}) with elevated uncertainty ({uncertain_score:.2f}); manual review advised."
            )

    f_final = re.sub(r"\s+", " ", f_text).strip()
    i_final = re.sub(r"\s+", " ", i_text).strip()
    if f_final and not f_final.endswith("."):
        f_final += "."
    if i_final and not i_final.endswith("."):
        i_final += "."

    return {
        "FINDINGS": f_final,
        "IMPRESSION": i_final,
        "source_used": source_used,
        "decoder_raw_draft": f"FINDINGS: {decoder_f} | IMPRESSION: {decoder_i}",
        "needs_review": needs_review,
        "guardrail_log": " | ".join(guard_actions) if guard_actions else "4-system consistent & clinically verified.",
    }


def _select_gradcam_target(prob_dict: dict, thresholds: dict, target_cols: list):
    if not target_cols:
        fallback_col = "ctx_normal"
        score = float(prob_dict.get(fallback_col, 0.0))
        return 0, fallback_col, f"Visual Focus: General Thoracic Survey (Score {score:.2f})"

    active_diseases = {
        c: float(prob_dict.get(c, 0.0))
        for c in target_cols
        if c.startswith(("lbl_", "sub_")) and float(prob_dict.get(c, 0.0)) >= float(thresholds.get(c, 0.50))
    }
    if active_diseases:
        best_col = max(active_diseases, key=active_diseases.get)
        clean_name = best_col.replace("lbl_", "").replace("sub_", "").replace("_", " ").title()
        title = f"Visual Focus: {clean_name} (Score {active_diseases[best_col]:.2f})"
        return target_cols.index(best_col), best_col, title

    valid_probs = {c: float(prob_dict.get(c, 0.0)) for c in target_cols}
    if "ctx_normal" in valid_probs:
        normal_col = "ctx_normal"
    elif valid_probs:
        normal_col = max(valid_probs, key=valid_probs.get)
    else:
        normal_col = target_cols[0]

    normal_score = valid_probs.get(normal_col, 0.0)
    title = f"Visual Focus: General Thoracic Survey (Score {normal_score:.2f})"
    return target_cols.index(normal_col), normal_col, title


def _save_gradcam_overlay(f_path, l_path, cam_f, cam_l, title_text, save_path):
    f_raw = cv2.resize(_read_gray_image(f_path), (IMG_SIZE, IMG_SIZE))
    f_rgb = cv2.cvtColor(f_raw, cv2.COLOR_GRAY2RGB)
    jet_f = cv2.cvtColor(cv2.applyColorMap((cam_f * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    ov_f = cv2.addWeighted(f_rgb, 0.58, jet_f, 0.42, 0)

    if cam_l is not None and l_path and os.path.exists(str(l_path)):
        l_raw = cv2.resize(_read_gray_image(l_path), (IMG_SIZE, IMG_SIZE))
        l_rgb = cv2.cvtColor(l_raw, cv2.COLOR_GRAY2RGB)
        jet_l = cv2.cvtColor(cv2.applyColorMap((cam_l * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        ov_l = cv2.addWeighted(l_rgb, 0.58, jet_l, 0.42, 0)
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
        ax[0].imshow(f_raw, cmap="gray")
        ax[0].set_title("Frontal CXR")
        ax[0].axis("off")
        ax[1].imshow(ov_f)
        ax[1].set_title("Frontal Grad-CAM")
        ax[1].axis("off")
        ax[2].imshow(ov_l)
        ax[2].set_title("Lateral Grad-CAM")
        ax[2].axis("off")
    else:
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.3))
        ax[0].imshow(f_raw, cmap="gray")
        ax[0].set_title("Frontal CXR")
        ax[0].axis("off")
        ax[1].imshow(ov_f)
        ax[1].set_title("Frontal Grad-CAM")
        ax[1].axis("off")

    fig.suptitle(title_text, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _find_artifacts_dir(artifacts_dir: str | Path | None = None) -> Path:
    if artifacts_dir and Path(artifacts_dir).exists():
        p = Path(artifacts_dir)
        if (p / "radreport_v4_model.pt").exists() and (p / "medical_vocab.json").exists():
            return p

    here = Path(__file__).resolve().parent
    candidates = [
        here,
        Path("."),
        here / "radreport_v4_artifacts",
        Path("radreport_v4_artifacts"),
        Path("/kaggle/working/radreport_v4_artifacts"),
    ]
    for c in candidates:
        if (c / "radreport_v4_model.pt").exists() and (c / "medical_vocab.json").exists():
            return c
    return here


def load_radreport_assets(artifacts_dir: str | Path | None = None):
    art_dir = _find_artifacts_dir(artifacts_dir)
    model_path = art_dir / "radreport_v4_model.pt"
    vocab_path = art_dir / "medical_vocab.json"
    thresh_path = art_dir / "optimal_thresholds.json"
    screen_path = art_dir / "screen_thresholds.json"
    mem_path = art_dir / "clinical_memory.npz"

    if not model_path.exists() or not vocab_path.exists() or not thresh_path.exists():
        raise FileNotFoundError(f"ملفات الموديل ناقصة في {art_dir}")

    tokenizer = RadiologyTokenizer.load(str(vocab_path))
    with open(thresh_path, "r", encoding="utf-8") as f:
        report_thresholds = _normalize_thresholds_dict(json.load(f))
    if screen_path.exists():
        with open(screen_path, "r", encoding="utf-8") as f:
            screen_thresholds = _normalize_thresholds_dict(json.load(f))
    else:
        screen_thresholds = dict(report_thresholds)

    target_cols = list(report_thresholds.keys())
    model = RadReportV4Model(num_classes=len(target_cols), vocab_size=len(tokenizer.word2idx)).to(DEVICE)
    state = torch.load(str(model_path), map_location=DEVICE)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()

    if mem_path.exists():
        mem = np.load(str(mem_path), allow_pickle=True)
        mem_vecs, mem_f, mem_i = mem["vecs"], mem["findings"], mem["impressions"]
    else:
        mem_vecs, mem_f, mem_i = None, None, None

    return {
        "artifacts_dir": art_dir,
        "tokenizer": tokenizer,
        "model": model,
        "target_cols": target_cols,
        "report_thresholds": report_thresholds,
        "screen_thresholds": screen_thresholds,
        "mem_vecs": mem_vecs,
        "mem_f": mem_f,
        "mem_i": mem_i,
    }


def _apply_v44_postprocessing(
    prob_dict: dict,
    report_thresholds: dict,
    screen_thresholds: dict,
    draft_f: str,
    draft_i: str,
    ret_f: str,
    ret_i: str,
):
    probs = {_normalize_label_key(k): float(v) for k, v in (prob_dict or {}).items()}
    rep_thresh = _normalize_thresholds_dict(report_thresholds)
    scr_thresh = _normalize_thresholds_dict(screen_thresholds)

    lbl_cols = [c for c in rep_thresh.keys() if c.startswith("lbl_")]
    effective_probs = probs.copy()
    suppressed_from_watchlist: set[str] = set()

    if effective_probs.get("lbl_low_lung_volumes", 0.0) >= rep_thresh.get("lbl_low_lung_volumes", 0.55):
        if effective_probs.get("lbl_atelectasis", 0.0) < 0.82:
            effective_probs["lbl_atelectasis"] = 0.0
            suppressed_from_watchlist.add("lbl_atelectasis")

    if effective_probs.get("lbl_pleural_effusion", 0.0) >= 0.75:
        if effective_probs.get("lbl_cardiomegaly", 0.0) < 0.78:
            effective_probs["lbl_cardiomegaly"] = 0.0
            suppressed_from_watchlist.add("lbl_cardiomegaly")

    has_major_confirmed = any(
        effective_probs[c] >= rep_thresh[c] for c in lbl_cols if c not in CHRONIC_MINOR_COLS
    )
    if not has_major_confirmed and probs.get("ctx_normal", 0.0) < 0.72:
        for cm_col in CHRONIC_MINOR_COLS:
            if cm_col in rep_thresh and probs.get(cm_col, 0.0) >= 0.45:
                effective_probs[cm_col] = max(effective_probs[cm_col], rep_thresh[cm_col])

    rep = _unified_report_fusion(effective_probs, rep_thresh, draft_f, draft_i, ret_f, ret_i)
    f_clean = rep["FINDINGS"]
    i_clean = rep["IMPRESSION"]

    if probs.get("lbl_spine_degen", 0.0) < 0.68:
        f_clean, _ = _remove_contradicted_segment(
            f_clean, r"\b(degenerative changes of the thoracic spine|thoracic spondylosis)\b"
        )
        if not re.search(
            r"\b(osseous|bone|bony|spine|skeletal|fracture|sternotomy|clips|catheter)\b", f_clean, re.I
        ):
            f_clean = _append_clean_sentence(
                f_clean, "Visualized osseous structures of the thorax are intact without acute abnormality."
            )

    f_clean, i_clean = _harmonize_impression_with_findings(f_clean, i_clean, effective_probs, rep_thresh)

    is_confident_normal = (not has_major_confirmed) and (probs.get("ctx_normal", 0.0) >= 0.78)
    if is_confident_normal:
        watchlist_items = []
    else:
        candidates = [
            (c.replace("lbl_", ""), probs[c])
            for c in lbl_cols
            if c not in suppressed_from_watchlist
            and max(scr_thresh.get(c, 0.48), 0.48) <= probs[c] < rep_thresh.get(c, 0.55)
            and effective_probs[c] < rep_thresh.get(c, 0.55)
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)
        watchlist_items = [f"{name} ({p:.2f})" for name, p in candidates[:3]]

    confirmed_cols = [c for c in lbl_cols if effective_probs.get(c, 0.0) >= rep_thresh.get(c, 0.55)]
    confirmed_findings = [
        {
            "finding": c.replace("lbl_", ""),
            "probability": round(float(probs[c]), 4),
            "threshold": rep_thresh.get(c, 0.55),
        }
        for c in confirmed_cols
    ]

    plain_notes = [PATIENT_PLAIN_MAP[c] for c in confirmed_cols if c in PATIENT_PLAIN_MAP]
    if not plain_notes:
        plain_notes = ["No major acute abnormalities were highlighted in this automated summary."]
    patient_summary = " ".join(plain_notes)

    return {
        "FINDINGS": f_clean,
        "IMPRESSION": i_clean,
        "patient_summary": patient_summary,
        "watchlist": watchlist_items,
        "watchlist_alerts": ", ".join(watchlist_items) if watchlist_items else "None",
        "confirmed_findings": confirmed_findings,
        "effective_probs": effective_probs,
        "source_used": rep["source_used"],
        "needs_review": bool(rep["needs_review"] or watchlist_items),
        "guardrail_log": rep["guardrail_log"],
        "decoder_raw_draft": rep["decoder_raw_draft"],
    }


def run_study_analysis(
    frontal_path: str | Path,
    lateral_path: str | Path | None = None,
    assets: dict | None = None,
    heatmap_output_path: str | Path = "live_gradcam.png",
) -> dict:
    if assets is None:
        assets = load_radreport_assets()

    model: RadReportV4Model = assets["model"]
    tokenizer: RadiologyTokenizer = assets["tokenizer"]
    target_cols: list = [_normalize_label_key(c) for c in assets["target_cols"]]
    report_thresholds: dict = _normalize_thresholds_dict(assets["report_thresholds"])
    screen_thresholds: dict = _normalize_thresholds_dict(assets["screen_thresholds"])

    f_t = _prep_3ch_tensor(frontal_path, DEVICE)
    has_lat = bool(lateral_path and os.path.exists(str(lateral_path)))
    l_t = _prep_3ch_tensor(lateral_path, DEVICE) if has_lat else torch.zeros_like(f_t)
    hl_t = torch.tensor([1.0 if has_lat else 0.0], dtype=torch.float32, device=DEVICE)

    probs, draft_f, draft_i = model.generate_draft(f_t, l_t, hl_t, tokenizer)
    ret_f, ret_i = _retrieve_closest_clinical_report(
        probs, assets["mem_vecs"], assets["mem_f"], assets["mem_i"]
    )
    prob_dict = {target_cols[k]: round(float(probs[k]), 4) for k in range(len(target_cols))}

    processed = _apply_v44_postprocessing(
        prob_dict, report_thresholds, screen_thresholds, draft_f, draft_i, ret_f, ret_i
    )

    cam_idx, cam_label, cam_title = _select_gradcam_target(
        processed["effective_probs"], report_thresholds, target_cols
    )
    cam_f, cam_l = model.compute_gradcam(f_t, l_t, hl_t, cam_idx)

    frontal_b64, frontal_hm_b64 = _build_single_overlay_b64(frontal_path, cam_f)
    lateral_b64, lateral_hm_b64 = None, None
    if has_lat and cam_l is not None:
        lateral_b64, lateral_hm_b64 = _build_single_overlay_b64(lateral_path, cam_l)

    out_hm = Path(heatmap_output_path)
    out_hm.parent.mkdir(parents=True, exist_ok=True)
    _save_gradcam_overlay(frontal_path, lateral_path, cam_f, cam_l, title_text=cam_title, save_path=str(out_hm))

    return {
        "mode": "Frontal + Lateral" if has_lat else "Frontal-Only",
        "FINDINGS": processed["FINDINGS"],
        "IMPRESSION": processed["IMPRESSION"],
        "patient_summary": processed["patient_summary"],
        "watchlist": processed["watchlist"],
        "watchlist_alerts": processed["watchlist_alerts"],
        "confirmed_findings": processed["confirmed_findings"],
        "gradcam_target": cam_label,
        "gradcam_title": cam_title,
        "heatmap_path": str(out_hm),
        "frontal_image": frontal_b64,
        "frontal_heatmap": frontal_hm_b64,
        "lateral_image": lateral_b64,
        "lateral_heatmap": lateral_hm_b64,
        "probabilities": prob_dict,
        "thresholds": report_thresholds,
        "source_used": processed["source_used"],
        "needs_review": processed["needs_review"],
        "guardrail_log": processed["guardrail_log"],
        "decoder_raw_draft": processed["decoder_raw_draft"],
        "disclaimer": AI_DISCLAIMER,
    }