# AI Coding – Bug Identification and Fix Report

## 1. Project Name
Support Ticket Triage Assistant

## 2. Objective
To use Generative AI to identify coding issues, suggest improvements, correct errors and improve application reliability.

## 3. Bug 1 – Incorrect Ticket Count Label

**File:** app.py

**Problem:**
The application used the name `open_tickets` while counting all uploaded tickets. However, the dataset does not contain a status column to distinguish open and closed tickets.

**Correction:**
- Replaced `open_tickets` with `ticket_count`.
- Updated all related references in the application.
- Changed dashboard labels to accurately represent total ticket counts.

**Result:**
Ticket statistics are now displayed with appropriate labels.

## 4. Bug 2 – AI Triage JSON Response Error

**File:** app.py

**Problem:**
During AI triage, some batches failed because the model did not return the expected JSON array.

**Error:**
"The model did not return a JSON array."

**Correction:**
- Reduced the AI processing batch size from 10 to 5.
- Reduced the number of tickets processed in each AI request.

**Result:**
The application successfully completed triage of 90 tickets after the change, without the previously observed batch errors.

## 5. Testing and Validation

The following tests were performed:

| Test | Observed Result |
|---|---|
| CSV Upload | Successful |
| Dashboard | Successful |
| Ticket Count Display | Successful |
| AI Triage | Successful |
| Triage of 90 Tickets | Successful |
| CSV Download | Available |
| Evaluation Module | Successful |

## 6. Evaluation Results

A 20-ticket provisional evaluation sample was used.

- Category Accuracy: 85%
- Priority Accuracy: 40%
- Enterprise P1 Recall: 75%
- P1 Listed First: Yes
- Replies Replaced: 2

Note: The evaluation labels were manually assigned and have not been independently verified. These results are preliminary.

## 7. AI Assistance

Generative AI was used to:
- Analyse the existing Python code.
- Identify coding and application issues.
- Suggest code corrections.
- Improve AI processing reliability.
- Assist with testing and documentation.

## 8. Conclusion

The AI Coding exercise helped identify application issues, implement corrections and improve the reliability of the Support Ticket Triage Assistant. Testing demonstrated successful dashboard operation, ticket processing and evaluation functionality.
