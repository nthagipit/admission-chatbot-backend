from __future__ import annotations

import re
from typing import Any


VALID_COLUMN_ROLES = (
    "stt",
    "admission_code",
    "major_code",
    "major_name",
    "major_group",
    "admission_method",
    "subject_combination",
    "quota",
    "enrollment_count",
    "admission_score",
    "tuition",
    "year",
    "note",
    "unknown",
)

# Ordered from more specific phrases to more general phrases.
HEADER_ROLE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("stt", ("stt", "số tt", "số thứ tự")),
    ("admission_code", ("mã xét tuyển", "mã đkxt")),
    ("major_code", ("mã ngành", "mã chương trình")),
    ("major_group", ("nhóm ngành", "lĩnh vực")),
    ("major_name", ("tên ngành", "tên chương trình", "các ngành", "ngành đào tạo", "ngành tuyển thẳng")),
    ("admission_method", ("phương thức",)),
    ("subject_combination", ("tổ hợp", "môn thi")),
    ("enrollment_count", ("số nhập học", "nhập học")),
    ("admission_score", ("điểm trúng tuyển", "điểm chuẩn", "điểm xét", "thang điểm", "mức điểm", "điểm thưởng")),
    ("quota", ("chỉ tiêu", "số lượng")),
    ("tuition", ("học phí", "đồng/tháng", "đồng/tín chỉ")),
    ("note", ("ghi chú",)),
    ("year", ("năm học", "năm tuyển sinh")),
]


def _norm(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


class ColumnRoleAnalyzer:
    """
    P4.3: Classify each column's semantic role using normalized header text
    and sample data values without modifying table rows.

    Separates `header_role` from `data_role`, prioritizes clear header
    evidence, records `has_role_conflict` when header and data disagree,
    and never promotes 7-digit regex matches to `major_code` without a header.
    """

    @staticmethod
    def _match_header_role(header_text: str) -> tuple[str, str]:
        norm_h = _norm(header_text)
        if not norm_h:
            return "unknown", "low"

        # Exact/short token check for "tt" so we don't match substrings inside words.
        tokens = re.findall(r"[^\W_]+", norm_h)
        if norm_h in ("tt", "stt") or "tt" in tokens or "stt" in tokens:
            return "stt", "high"

        # Check multi-level header leaf first (part after " / ") to resolve e.g. "Năm 2025 / Số lượng" -> quota.
        parts = [p.strip() for p in norm_h.split("/") if p.strip()]
        search_targets = list(reversed(parts)) if len(parts) > 1 else [norm_h]

        for target in search_targets:
            for role, keywords in HEADER_ROLE_RULES:
                if any(kw in target for kw in keywords):
                    # Disambiguate "Tên chương trình đào tạo, ngành, nhóm ngành xét tuyển" -> major_name over major_group.
                    if role == "major_group" and any(k in target for k in ("tên", "ngành")):
                        continue
                    return role, "high"

        if re.fullmatch(r"năm\s*\d{4}", norm_h) or norm_h == "năm":
            return "year", "medium"

        return "unknown", "low"

    @staticmethod
    def _match_data_role(samples: list[str]) -> tuple[str, str]:
        nonempty = [s.strip() for s in samples if s and s.strip()]
        if not nonempty:
            return "unknown", "low"

        stt_matches = sum(1 for s in nonempty if re.fullmatch(r"\d{1,3}[.)]?", s))
        if stt_matches / len(nonempty) >= 0.8:
            return "stt", "medium"

        code_matches = sum(1 for s in nonempty if re.fullmatch(r"\d{7}[A-Z]{0,3}", s))
        if code_matches / len(nonempty) >= 0.7:
            return "major_code", "medium"

        tuition_matches = sum(1 for s in nonempty if "đồng/" in s.lower() or "nghị định" in s.lower())
        if tuition_matches / len(nonempty) >= 0.5:
            return "tuition", "medium"

        method_matches = sum(1 for s in nonempty if re.match(r"^(100|200|301|303|402|405|500)\s*-", s))
        if method_matches / len(nonempty) >= 0.5:
            return "admission_method", "medium"

        return "unknown", "low"

    def analyze(
        self,
        rows: list[list[str]],
        header_row_indices: list[int],
        column_headers: list[str],
    ) -> list[dict[str, Any]]:
        col_count = max(
            len(column_headers),
            max((len(r) for r in rows), default=0),
        )
        header_set = set(header_row_indices)
        data_rows = [row for idx, row in enumerate(rows) if idx not in header_set]

        results: list[dict[str, Any]] = []
        for col_idx in range(col_count):
            header_label = column_headers[col_idx] if col_idx < len(column_headers) else ""
            header_role, header_conf = self._match_header_role(header_label)

            samples = [
                str(r[col_idx] or "").strip()
                for r in data_rows[:25]
                if col_idx < len(r)
            ]
            data_role, data_conf = self._match_data_role(samples)

            has_role_conflict = (
                header_role != "unknown"
                and data_role != "unknown"
                and header_role != data_role
            )

            if header_role != "unknown":
                final_role = header_role
                if data_role == header_role:
                    role_source = "header_and_data"
                    confidence = "high"
                elif has_role_conflict:
                    role_source = "header"
                    confidence = "medium" if header_conf == "high" else header_conf
                else:
                    role_source = "header"
                    confidence = header_conf
            elif data_role != "unknown" and data_role != "major_code":
                # Never infer major_code solely from 7-digit regex when header is absent.
                final_role = data_role
                role_source = "data"
                confidence = data_conf
            else:
                final_role = "unknown"
                role_source = "none"
                confidence = "low"

            results.append({
                "column_index": col_idx,
                "header": header_label,
                "header_role": header_role,
                "data_role": data_role,
                "role": final_role,
                "role_source": role_source,
                "confidence": confidence,
                "has_role_conflict": has_role_conflict,
            })

        return results
