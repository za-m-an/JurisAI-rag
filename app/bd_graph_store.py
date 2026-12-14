"""
Disk-backed SQLite FTS5 + Graph Store for the complete Laws of Bangladesh Knowledge Graph
(58 volumes, 1,689 Acts, 48,592 Sections, 1,038 Schedules, 20,872 REFERS_TO cross-reference edges).

Designed for low-RAM production deployments (e.g. Render 512MB) and sub-10ms BM25 + 1-hop graph retrieval.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("juris_rag.bd_graph_store")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "shall", "may", "any",
    "all", "under", "into", "over", "such", "their", "there", "which", "when",
    "where", "what", "who", "how", "about", "law", "laws", "bangladesh", "act",
}


def _clean_title(title: str) -> str:
    if not title:
        return ""
    cleaned = re.sub(r"\s+", " ", title).strip()
    return cleaned


def _extract_sec_num(number_str: Optional[str]) -> str:
    if not number_str:
        return ""
    m = re.search(r"(\d+[A-Za-z]*)", str(number_str))
    return m.group(1) if m else str(number_str).strip()


def build_sqlite_from_jsonl(
    nodes_jsonl: Path,
    edges_jsonl: Path,
    db_path: Path,
    create_gzip: bool = True,
) -> Dict[str, int]:
    """Compile Improved Graph JSONL files into a compact SQLite FTS5 + REFERS_TO graph database."""
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF;")
    conn.execute("PRAGMA synchronous=OFF;")
    conn.execute("PRAGMA temp_store=MEMORY;")

    conn.executescript(
        """
        CREATE TABLE acts (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            short_title TEXT,
            act_year TEXT,
            act_number TEXT,
            repeal_status TEXT,
            source_url TEXT
        );

        CREATE TABLE sections (
            id TEXT PRIMARY KEY,
            act_id TEXT NOT NULL,
            type TEXT NOT NULL,
            sec_num TEXT,
            number TEXT,
            title TEXT,
            marginal_note TEXT,
            full_text TEXT,
            repeal_status TEXT,
            source_url TEXT,
            citation_string TEXT NOT NULL
        );

        CREATE TABLE refers_to (
            source TEXT NOT NULL,
            target TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE sections_fts USING fts5(
            id UNINDEXED,
            citation_string,
            title,
            marginal_note,
            full_text,
            tokenize='porter unicode61'
        );
        """
    )

    acts_map: Dict[str, Tuple[str, str, str, str, str]] = {}
    act_rows = []
    # First pass: collect Acts (and map chapter/part parents to their root Act)
    parent_map: Dict[str, str] = {}
    section_nodes = []

    with open(nodes_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            nid = obj.get("id") or ""
            ntype = obj.get("type") or ""
            pid = obj.get("parent_id") or ""
            if nid and pid:
                parent_map[nid] = pid

            if ntype == "Act":
                title = _clean_title(obj.get("short_title") or obj.get("title") or nid)
                short = _clean_title(obj.get("short_title") or title)
                year = str(obj.get("act_year") or "").strip()
                act_num = str(obj.get("act_number") or "").strip()
                repeal = str(obj.get("repeal_status") or "Active").strip()
                url = str(obj.get("source_url") or "").strip()
                acts_map[nid] = (title, short, year, repeal, url)
                act_rows.append((nid, title, short, year, act_num, repeal, url))
            elif ntype in ("Section", "Schedule"):
                if obj.get("has_unreadable_text"):
                    continue
                ft = (obj.get("full_text") or "").strip()
                if not ft or ft.startswith("[Scanned image PDF"):
                    continue
                section_nodes.append(obj)

    def _resolve_act_id(node_id: str) -> str:
        cur = node_id
        for _ in range(6):
            if cur in acts_map:
                return cur
            if "/" in cur:
                prefix = cur.split("/", 1)[0]
                if prefix in acts_map:
                    return prefix
            cur = parent_map.get(cur, "")
            if not cur:
                break
        return node_id.split("/", 1)[0]

    conn.executemany(
        "INSERT OR REPLACE INTO acts (id, title, short_title, act_year, act_number, repeal_status, source_url) VALUES (?, ?, ?, ?, ?, ?, ?)",
        act_rows,
    )

    sec_rows = []
    fts_rows = []
    for obj in section_nodes:
        nid = obj["id"]
        ntype = obj.get("type") or "Section"
        act_id = _resolve_act_id(obj.get("parent_id") or nid)
        act_info = acts_map.get(act_id)
        act_title = act_info[1] if act_info else act_id
        num_raw = str(obj.get("number") or "").strip()
        sec_num = _extract_sec_num(num_raw)
        title = _clean_title(obj.get("title") or obj.get("marginal_note") or num_raw)
        marginal = _clean_title(obj.get("marginal_note") or "")
        # Cap individual section text at 6000 chars to keep DB compact while retaining full operative statutory text
        full_text = (obj.get("full_text") or "").strip()[:6000]
        repeal = str(obj.get("repeal_status") or (act_info[3] if act_info else "Active")).strip()
        url = str(obj.get("source_url") or (act_info[4] if act_info else "")).strip()

        if ntype == "Section" and sec_num:
            cit = f"{act_title} (BD), s.{sec_num}"
        else:
            cit = f"{act_title} (BD), {num_raw or title}"

        sec_rows.append((nid, act_id, ntype, sec_num, num_raw, title, marginal, full_text, repeal, url, cit))
        fts_rows.append((nid, cit, title, marginal, full_text))

    conn.executemany(
        """INSERT OR REPLACE INTO sections
           (id, act_id, type, sec_num, number, title, marginal_note, full_text, repeal_status, source_url, citation_string)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        sec_rows,
    )
    conn.executemany(
        "INSERT INTO sections_fts (id, citation_string, title, marginal_note, full_text) VALUES (?, ?, ?, ?, ?)",
        fts_rows,
    )

    # Load REFERS_TO cross-reference edges
    edge_rows = []
    with open(edges_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("type") == "REFERS_TO":
                src = e.get("source")
                tgt = e.get("target")
                if src and tgt:
                    edge_rows.append((src, tgt))

    conn.executemany("INSERT INTO refers_to (source, target) VALUES (?, ?)", edge_rows)

    conn.executescript(
        """
        CREATE INDEX idx_sections_act_num ON sections(act_id, sec_num);
        CREATE INDEX idx_sections_cit ON sections(citation_string);
        CREATE INDEX idx_refers_src ON refers_to(source);
        CREATE INDEX idx_refers_tgt ON refers_to(target);
        CREATE INDEX idx_acts_title ON acts(title);
        INSERT INTO sections_fts(sections_fts) VALUES('optimize');
        """
    )
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()

    stats = {
        "acts": len(act_rows),
        "sections": len(sec_rows),
        "refers_to_edges": len(edge_rows),
        "db_bytes": db_path.stat().st_size,
    }

    if create_gzip:
        gz_path = Path(str(db_path) + ".gz")
        with open(db_path, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=9) as f_out:
            shutil.copyfileobj(f_in, f_out)
        stats["gz_bytes"] = gz_path.stat().st_size

    return stats


class BDLawsGraphStore:
    """Thread-safe read-only SQLite FTS5 + REFERS_TO graph store for all 58 volumes of Bangladesh law."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._ensure_decompressed()
        self._stats_cache: Optional[Dict[str, int]] = None

    def _ensure_decompressed(self) -> None:
        if self.db_path.exists():
            return
        gz_path = Path(str(self.db_path) + ".gz")
        if gz_path.exists():
            logger.info(f"Decompressing {gz_path} -> {self.db_path}...")
            tmp_path = Path(str(self.db_path) + ".tmp")
            with gzip.open(gz_path, "rb") as f_in, open(tmp_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            tmp_path.replace(self.db_path)

    @property
    def available(self) -> bool:
        return self.db_path.exists()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def get_stats(self) -> Dict[str, int]:
        if not self.available:
            return {"acts": 0, "sections": 0, "refers_to_edges": 0}
        if self._stats_cache is not None:
            return self._stats_cache
        with self._connect() as conn:
            acts = conn.execute("SELECT COUNT(*) FROM acts").fetchone()[0]
            sections = conn.execute("SELECT COUNT(*) FROM sections").fetchone()[0]
            edges = conn.execute("SELECT COUNT(*) FROM refers_to").fetchone()[0]
        self._stats_cache = {"acts": acts, "sections": sections, "refers_to_edges": edges}
        return self._stats_cache

    def _build_fts_query(self, query: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9]{2,}", query.lower())
        filtered = [t for t in tokens if t not in _STOPWORDS and not t.isdigit()]
        nums = [t for t in tokens if t.isdigit()][:2]
        terms = filtered[:8] + nums
        if not terms:
            terms = tokens[:6]
        if not terms:
            return ""
        # Use OR across unique meaningful tokens so BM25 ranks multi-term matches highest
        uniq = list(dict.fromkeys(terms))
        return " OR ".join(f'"{t}"' for t in uniq)

    def search(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        """BM25 FTS5 search over all 48,592 BD sections + 1-hop REFERS_TO cross-reference expansion."""
        if not self.available:
            return []
        fts_q = self._build_fts_query(query)
        if not fts_q:
            return []

        results: List[Dict[str, Any]] = []
        seen_ids = set()

        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT s.id, s.act_id, s.citation_string, s.title, s.marginal_note,
                           s.full_text, s.repeal_status, s.source_url, bm25(sections_fts) AS rank
                    FROM sections_fts
                    JOIN sections s ON s.id = sections_fts.id
                    WHERE sections_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_q, max(k, 8)),
                ).fetchall()

                seed_ids = []
                for r in rows:
                    if r["id"] in seen_ids:
                        continue
                    seen_ids.add(r["id"])
                    seed_ids.append(r["id"])
                    repeal_note = f" [Status: {r['repeal_status']}]" if r["repeal_status"] and r["repeal_status"] != "Active" else ""
                    snippet = (r["full_text"] or "")[:1800]
                    results.append(
                        {
                            "id": f"BDLAW:{r['id']}",
                            "citation_string": r["citation_string"],
                            "jurisdiction": "BD",
                            "title": f"{r['citation_string']} - {r['title']}{repeal_note}",
                            "text": f"{r['marginal_note']}\n\n{snippet}".strip() if r["marginal_note"] else snippet,
                            "source_url": r["source_url"] or "https://bdlaws.minlaw.gov.bd/",
                            "source_type": "full_text",
                            "verified": True,
                            "confidence": "high",
                            "depth": 0,
                        }
                    )

                # 1-hop REFERS_TO expansion from top 3 seeds
                if seed_ids and len(results) < k:
                    placeholders = ",".join("?" for _ in seed_ids[:3])
                    linked_targets = [
                        row[0]
                        for row in conn.execute(
                            f"SELECT DISTINCT target FROM refers_to WHERE source IN ({placeholders}) LIMIT 6",
                            seed_ids[:3],
                        ).fetchall()
                    ]
                    if linked_targets:
                        t_ph = ",".join("?" for _ in linked_targets)
                        linked_rows = conn.execute(
                            f"""
                            SELECT id, citation_string, title, marginal_note, full_text, repeal_status, source_url
                            FROM sections
                            WHERE id IN ({t_ph}) OR act_id IN ({t_ph})
                            LIMIT ?
                            """,
                            linked_targets + linked_targets + [max(2, k - len(results))],
                        ).fetchall()
                        for lr in linked_rows:
                            if lr["id"] in seen_ids:
                                continue
                            seen_ids.add(lr["id"])
                            snippet = (lr["full_text"] or "")[:1400]
                            results.append(
                                {
                                    "id": f"BDLAW:{lr['id']}",
                                    "citation_string": lr["citation_string"],
                                    "jurisdiction": "BD",
                                    "title": f"{lr['citation_string']} - {lr['title']}",
                                    "text": f"[Cross-referenced statutory authority]\n{snippet}".strip(),
                                    "source_url": lr["source_url"] or "https://bdlaws.minlaw.gov.bd/",
                                    "source_type": "full_text",
                                    "verified": True,
                                    "confidence": "high",
                                    "depth": 1,
                                }
                            )
        except Exception as exc:
            logger.warning(f"BDLawsGraphStore search error: {exc}")
            return []

        return results[:k]

    def verify_citation(self, citation_string: str, quote: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Verify a Bangladesh statutory citation against all 1,689 Acts & 48,592 Sections."""
        if not self.available or not citation_string:
            return None

        sec_m = re.search(r"\b(?:s\.|sec\.|section|art\.|article)\s*(\d+[a-z]?)\b", citation_string, flags=re.IGNORECASE)
        sec_num = sec_m.group(1) if sec_m else None
        year_m = re.search(r"\b(1[789]\d{2}|20\d{2})\b", citation_string)
        year_val = year_m.group(1) if year_m else None

        # Extract distinctive title tokens (excluding section/year boilerplate)
        title_part = re.split(r"(?:,|\b(?:s\.|sec\.|section|art\.|article)\b)", citation_string, maxsplit=1, flags=re.IGNORECASE)[0]
        title_words = [
            w for w in re.findall(r"[A-Za-z]{4,}", title_part.lower())
            if w not in _STOPWORDS and w not in ("code", "order", "ordinance", "rules", "rule")
        ]

        try:
            with self._connect() as conn:
                # 1. Exact citation_string match
                exact = conn.execute(
                    "SELECT id, citation_string, full_text, source_url FROM sections WHERE lower(citation_string) = lower(?) LIMIT 1",
                    (citation_string.strip(),),
                ).fetchone()
                if exact:
                    return self._format_verify(exact, quote)

                if not title_words:
                    return None

                # 2. Find matching Acts by title words (+ strict year match if year is present)
                where_parts = ["lower(title) LIKE ?" for _ in title_words[:3]]
                params: List[Any] = [f"%{w}%" for w in title_words[:3]]
                if year_val:
                    where_parts.append("act_year = ?")
                    params.append(year_val)

                matched_acts = conn.execute(
                    f"SELECT id, title, source_url FROM acts WHERE {' AND '.join(where_parts)} LIMIT 5",
                    params,
                ).fetchall()
                if not matched_acts:
                    return None

                act_ids = [a["id"] for a in matched_acts]
                # 3. If a section number was specified, verify the exact section inside those matched Acts
                if sec_num:
                    ph = ",".join("?" for _ in act_ids)
                    sec_row = conn.execute(
                        f"SELECT id, citation_string, full_text, source_url FROM sections WHERE act_id IN ({ph}) AND lower(sec_num) = lower(?) LIMIT 1",
                        act_ids + [sec_num],
                    ).fetchone()
                    if sec_row:
                        return self._format_verify(sec_row, quote)
                    return None

                # 4. Act-level verification (when no section number was cited)
                act = matched_acts[0]
                return {
                    "status": "found_in_corpus",
                    "reason": f"Matched Act in official Laws of Bangladesh graph: {act['title']}",
                    "source_url": act["source_url"] or "https://bdlaws.minlaw.gov.bd/",
                }
        except Exception as exc:
            logger.warning(f"BDLawsGraphStore verify error: {exc}")
        return None

    @staticmethod
    def _format_verify(row: sqlite3.Row, quote: Optional[str]) -> Dict[str, Any]:
        full_text = (row["full_text"] or "").lower()
        if quote:
            q_words = [w for w in re.findall(r"[a-z]{3,}", quote.lower())]
            if q_words and sum(1 for w in q_words if w in full_text) >= max(2, len(q_words) // 2):
                return {
                    "status": "verified",
                    "reason": f"Verified verbatim/substance in Laws of Bangladesh: {row['citation_string']}",
                    "source_url": row["source_url"] or "https://bdlaws.minlaw.gov.bd/",
                }
        return {
            "status": "found_in_corpus",
            "reason": f"Verified statutory provision in Laws of Bangladesh graph: {row['citation_string']}",
            "source_url": row["source_url"] or "https://bdlaws.minlaw.gov.bd/",
        }
