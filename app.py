"""Pure logic for the Support Ticket Triage Assistant.

All counting, filtering, sorting and validation happens here in pandas or plain Python.
The LLM only returns a category, a priority, a reason and a reply for each ticket.
"""
import json
import re

import pandas as pd

REQUIRED_COLUMNS = ["ticket_id", "customer_tier", "channel", "subject", "description", "created_at"]
PROMPT_COLUMNS = ["ticket_id", "customer_tier", "channel", "subject", "description"]
CATEGORIES = ["Billing", "Technical", "Account", "Feature Request", "Other"]
PRIORITIES = ["P1", "P2", "P3", "P4"]
NEEDS_REVIEW = "Needs review"
TIERS = ["Free", "Pro", "Enterprise"]
CHANNELS = ["Email", "Chat", "Phone"]
TIER_ORDER = {"Enterprise": 0, "Pro": 1, "Free": 2}
MAX_REPLY_WORDS = 100
BATCH_SIZE = 10
MAX_ATTEMPTS = 2
MODEL_NAME = "openai/gpt-oss-20b"

TEAM_FOR_CATEGORY = {
    "Billing": "billing",
    "Technical": "technical support",
    "Account": "account",
    "Feature Request": "product",
    "Other": "support",
}

# Promises the reply must never make: refunds, credits, compensation, dates or time frames.
UNSAFE_REPLY = re.compile(
    r"refund|guarantee|compensat|\bcredit\b|\bwithin\s+\d+"
    r"|\b\d+\s*(?:day|days|hour|hours|week|weeks|month|months)\b"
    r"|\b(?:today|tomorrow)\b|\bnext\s+week\b"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\b(?:january|february|march|april|june|july|august|september|october|november|december)\b"
    r"|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
    re.IGNORECASE,
)


def safe_reply(category):
    """A fixed reply that makes no promises. Used when the AI reply is missing or unsafe."""
    team = TEAM_FOR_CATEGORY.get(category, "support")
    return (
        f"Thank you for contacting us. We have received your ticket and our {team} team "
        "is reviewing it. We will follow up with you as soon as we have an update."
    )


# ---------- Validation and cleaning ----------

def validate_dataframe(df):
    """Return a list of error messages. An empty list means the file is usable."""
    if df is None or df.empty:
        return ["The file is empty or has no rows. Upload a CSV with at least one ticket."]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [
            "Missing required column(s): " + ", ".join(missing)
            + ". Required columns are: " + ", ".join(REQUIRED_COLUMNS) + "."
        ]
    return []


def clean_dataframe(df):
    out = df.copy()
    for col in ["ticket_id", "customer_tier", "channel", "subject", "description"]:
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["created_at"] = pd.to_datetime(out["created_at"], errors="coerce")
    return out


def data_warnings(df):
    warnings = []
    bad_tier = (~df["customer_tier"].isin(TIERS)).sum()
    bad_channel = (~df["channel"].isin(CHANNELS)).sum()
    empty_text = ((df["subject"] == "") & (df["description"] == "")).sum()
    duplicates = df["ticket_id"].duplicated().sum()
    if bad_tier:
        warnings.append(f"{bad_tier} row(s) have a customer_tier other than Free, Pro or Enterprise.")
    if bad_channel:
        warnings.append(f"{bad_channel} row(s) have a channel other than Email, Chat or Phone.")
    if empty_text:
        warnings.append(f"{empty_text} row(s) have no subject or description.")
    if duplicates:
        warnings.append(f"{duplicates} duplicate ticket_id value(s) found.")
    return warnings


# ---------- Counts (pandas only) ----------

def ticket_counts(df):
    """Counts by channel and by customer tier. The dataset has no status column,
    so every row is treated as an open ticket."""
    by_channel = (
        df.groupby("channel").size().reindex(CHANNELS, fill_value=0)
        .rename("open_tickets").reset_index()
    )
    by_tier = (
        df.groupby("customer_tier").size().reindex(TIERS, fill_value=0)
        .rename("open_tickets").reset_index()
    )
    return by_channel, by_tier


# ---------- Building prompts and calling the model ----------

def _escape(text):
    return text.replace("<", "&lt;").replace(">", "&gt;")


def build_messages(system_prompt, batch_df):
    """Send only the columns the prompt needs, one JSON object per ticket,
    inside clear delimiters so ticket text is treated as data."""
    lines = []
    for _, row in batch_df[PROMPT_COLUMNS].iterrows():
        lines.append(json.dumps({
            "ticket_id": row["ticket_id"],
            "customer_tier": row["customer_tier"],
            "channel": row["channel"],
            "subject": _escape(row["subject"]),
            "description": _escape(row["description"]),
        }, ensure_ascii=False))
    user = (
        "Triage the tickets between the markers. Each line is one ticket as JSON data. "
        "Return only the JSON array.\n<tickets>\n" + "\n".join(lines) + "\n</tickets>"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]


def call_groq(client, messages, model=MODEL_NAME):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=2000,
    )
    return response.choices[0].message.content or ""


# ---------- Parsing and checking AI output ----------

def parse_model_output(text):
    """Accept a bare JSON array, or an array surrounded by extra text."""
    text = (text or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            raise ValueError("The model did not return a JSON array.")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"The model output was not valid JSON: {exc}") from exc
    if isinstance(data, dict) and "tickets" in data:
        data = data["tickets"]
    if not isinstance(data, list):
        raise ValueError("The model output was not a list of tickets.")
    return data


def normalise_result(item, ticket_id):
    """Check one AI result. Unknown values are corrected and the change is recorded in flags."""
    flags = []

    category = str(item.get("category", "")).strip()
    if category not in CATEGORIES:
        flags.append(f"category '{category}' not recognised, set to Other")
        category = "Other"

    priority = str(item.get("priority", "")).strip().upper()
    if priority not in PRIORITIES:
        flags.append(f"priority '{priority}' not recognised, needs review")
        priority = NEEDS_REVIEW

    reason = str(item.get("reason", "")).strip()[:200]
    if not reason:
        reason = "No reason given"
        flags.append("no reason given")

    reply = str(item.get("reply", "")).strip()
    words = reply.split()
    if not reply:
        reply = safe_reply(category)
        flags.append("empty reply, safe template used")
    elif UNSAFE_REPLY.search(reply):
        reply = safe_reply(category)
        flags.append("reply made a promise or gave a date, safe template used")
    elif len(words) > MAX_REPLY_WORDS:
        reply = " ".join(words[:MAX_REPLY_WORDS])
        flags.append(f"reply cut to {MAX_REPLY_WORDS} words")

    return {
        "ticket_id": str(ticket_id),
        "category": category,
        "priority": priority,
        "reason": reason,
        "reply": reply,
        "flags": "; ".join(flags),
    }


def run_triage(df, client, system_prompt, on_batch=None):
    """Triage every ticket in batches. Returns (results, errors). Never raises on AI failures."""
    results, errors = [], []
    seen = set()
    batches = [df.iloc[i:i + BATCH_SIZE] for i in range(0, len(df), BATCH_SIZE)]
    for n, batch in enumerate(batches, start=1):
        ids = set(batch["ticket_id"])
        items, last_error = None, None
        for _ in range(MAX_ATTEMPTS):
            try:
                text = call_groq(client, build_messages(system_prompt, batch))
                items = parse_model_output(text)
                break
            except Exception as exc:  # network, key, rate-limit or bad output
                last_error = exc
        if items is None:
            errors.append(f"Batch {n}: {last_error}")
        else:
            for item in items:
                if not isinstance(item, dict):
                    continue
                tid = str(item.get("ticket_id", "")).strip()
                if tid in ids and tid not in seen:
                    seen.add(tid)
                    results.append(normalise_result(item, tid))
        if on_batch:
            on_batch(n, len(batches))
    return results, errors


def merge_results(df, results):
    """Attach AI results to tickets. Tickets with no AI result are marked for review."""
    columns = ["ticket_id", "category", "priority", "reason", "reply", "flags"]
    res = pd.DataFrame(results, columns=columns)
    merged = df.merge(res, on="ticket_id", how="left")
    missing = merged["category"].isna()
    merged.loc[missing, "category"] = "Other"
    merged.loc[missing, "priority"] = NEEDS_REVIEW
    merged.loc[missing, "reason"] = "No AI result returned for this ticket"
    merged.loc[missing, "reply"] = ""
    merged.loc[missing, "flags"] = "no AI result, no reply drafted"
    merged["flags"] = merged["flags"].fillna("")
    return merged


# ---------- Ordering and filtering (pandas only) ----------

def order_triage(df):
    """Enterprise tickets marked P1 are always listed first. Then P1 to P4, then tier, then oldest.
    This ordering is enforced here, after the AI step, not by the model."""
    out = df.copy()
    out["_ent_p1"] = ((out["customer_tier"] == "Enterprise") & (out["priority"] == "P1")).astype(int)
    out["_prio"] = out["priority"].map({"P1": 0, "P2": 1, "P3": 2, "P4": 3}).fillna(4)
    out["_tier"] = out["customer_tier"].map(TIER_ORDER).fillna(3)
    out = out.sort_values(
        ["_ent_p1", "_prio", "_tier", "created_at"],
        ascending=[False, True, True, True],
        kind="mergesort",
    )
    return out.drop(columns=["_ent_p1", "_prio", "_tier"]).reset_index(drop=True)


def filter_priority(df, priorities):
    if not priorities:
        return df.iloc[0:0]
    return df[df["priority"].isin(priorities)]
