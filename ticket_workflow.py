import csv
import re
from datetime import date
from pathlib import Path
from typing import Dict, List


ORDER_ID_PATTERN = re.compile(r"^ORD-(\d+)$")
IT_TICKET_PATTERN = re.compile(r"^IT-(\d+)$")


def build_similarity_query(title: str, description: str, notes: str) -> str:
    return (
        f"Title: {title.strip()}\n"
        f"Description: {description.strip()}\n"
        f"Notes: {notes.strip()}"
    ).strip()


def filter_similar_instances(results: List[Dict], min_score: float) -> List[Dict]:
    return [item for item in results if float(item.get("score", 0.0)) >= min_score]


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [{k: (v or "").strip() for k, v in row.items()} for row in reader]


def _read_headers(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        return next(reader)


def _next_order_number(detail_rows: List[Dict[str, str]], note_rows: List[Dict[str, str]]) -> int:
    max_num = 10000
    for row in detail_rows + note_rows:
        value = row.get("OrderID", "")
        match = ORDER_ID_PATTERN.match(value)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def _next_it_ticket_number(note_rows: List[Dict[str, str]]) -> int:
    max_num = 45000
    for row in note_rows:
        value = row.get("ITSupportTicket", "")
        match = IT_TICKET_PATTERN.match(value)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def _next_etl_id(detail_rows: List[Dict[str, str]]) -> int:
    max_num = 1000
    for row in detail_rows:
        value = row.get("ETLLifeCycle_ID", "")
        if value.isdigit():
            max_num = max(max_num, int(value))
    return max_num + 1


def _next_help_sort(note_rows: List[Dict[str, str]]) -> int:
    max_num = 0
    for row in note_rows:
        value = row.get("HelpRequestSortedAscending", "")
        if value.isdigit():
            max_num = max(max_num, int(value))
    return max_num + 1


def _append_row(path: Path, fieldnames: List[str], row: Dict[str, str]) -> None:
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def create_ticket_from_user_input(
    title: str,
    description: str,
    notes: str,
    ticket_details_csv: Path,
    resolution_notes_csv: Path,
    created_by: str = "streamlit.user",
) -> Dict[str, str]:
    detail_rows = _read_rows(ticket_details_csv)
    note_rows = _read_rows(resolution_notes_csv)
    detail_headers = _read_headers(ticket_details_csv)
    note_headers = _read_headers(resolution_notes_csv)

    next_order_num = _next_order_number(detail_rows, note_rows)
    next_it_num = _next_it_ticket_number(note_rows)
    next_etl_num = _next_etl_id(detail_rows)
    next_help_sort = _next_help_sort(note_rows)

    order_id = f"ORD-{next_order_num:05d}"
    it_ticket = f"IT-{next_it_num:05d}"
    today = date.today().isoformat()

    detail_row = {field: "" for field in detail_headers}
    detail_row.update(
        {
            "ETLLifeCycle_ID": str(next_etl_num),
            "OrderID": order_id,
            "SaleType": "Support",
            "OrderTakenDate": today,
            "CustomerName": "Unknown",
            "SourceType": "Manual",
            "Source": "TicketCreationApp",
            "ErrorPresent": "No",
            "Residual_lt60days": "No",
            "Unit": "USD",
            "BillDate": today,
            "ServiceAddressCountry": "US",
            "Market": "Unknown",
            "SenttoAPIP": "No",
            "ProductName": title.strip()[:120],
            "SourceDate": today,
            "MRC": "0.00",
            "APIPCommission": "0.00",
            "data_load_id": f"manual-{order_id.lower()}",
            "data_load_id_date": today,
            "IsValidError": "Yes",
            "SimplifiedErrorMessage": "User-created support ticket",
            "IsSPOwnerSwitch": "No",
            "NRC": "0.00",
            "CompensationPlan": "Manual_Create",
        }
    )

    note_row = {field: "" for field in note_headers}
    note_row.update(
        {
            "OrderID": order_id,
            "TicketResolutionNotes": notes.strip(),
            "HelpRequestSortedAscending": str(next_help_sort),
            "Status": "Open",
            "ITSupportTicket": it_ticket,
            "OtherSubject": title.strip(),
            "UserIssueCategory": "General",
            "LastModifiedDate": today,
            "LastModifiedBy": created_by,
            "IssueDetailCategory": "User Submitted",
            "CreatedDate": today,
            "Description": description.strip(),
            "Owner": "support.queue",
            "AdminCommentsHistory": "Created after duplicate/similarity check.",
            "DescriptionVaricent": description.strip(),
        }
    )

    _append_row(ticket_details_csv, detail_headers, detail_row)
    _append_row(resolution_notes_csv, note_headers, note_row)

    return {
        "order_id": order_id,
        "it_support_ticket": it_ticket,
        "created_date": today,
    }
