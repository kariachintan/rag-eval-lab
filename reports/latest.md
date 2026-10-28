# RAG evaluation report

Generated 2026-10-28 18:35 UTC, Python 3.12.3. 40 questions (5 unanswerable), k=5. Answerer: `extractive` (offline extractive, not a model)

| chunking | retriever | chunks | R@1 | R@3 | R@5 | MRR | answer acc | false abstain | correct abstain | grounded |
|---|---|---|---|---|---|---|---|---|---|---|
| whole-doc | bm25 | 20 | 0.857 | 0.914 | 0.914 | 0.886 | 0.486 | 0.257 | 0.8 | 1.0 |
| whole-doc | tfidf | 20 | 0.857 | 0.914 | 0.914 | 0.886 | 0.486 | 0.257 | 0.8 | 1.0 |
| fixed-40w-10o | bm25 | 38 | 0.857 | 0.914 | 0.914 | 0.886 | 0.4 | 0.257 | 0.8 | 1.0 |
| fixed-40w-10o | tfidf | 38 | 0.829 | 0.914 | 0.914 | 0.871 | 0.371 | 0.257 | 0.8 | 1.0 |
| sentence-2 | bm25 | 69 | 0.857 | 0.914 | 0.914 | 0.881 | 0.514 | 0.257 | 0.8 | 1.0 |
| sentence-2 | tfidf | 69 | 0.857 | 0.886 | 0.886 | 0.871 | 0.514 | 0.257 | 0.8 | 1.0 |

Metric notes: recall and MRR are document-level (chunks deduped to their source doc). answer acc = gold answer span found in the answer. false abstain = answerable questions where the answerer said it did not know. correct abstain = unanswerable questions where it did. grounded = answers whose numbers and cited source all appear in retrieved text.

## Misses for the best configuration (sentence-2 + bm25)

| q | question | gold rank | answered | note |
|---|---|---|---|---|
| q01 | How long do I have to return an item? | 1 | To start a return, open the order in your account and choose Return it | wrong/partial answer |
| q06 | How long is a password reset link valid? | 1 | To reset your password, choose Forgot password on the sign-in page. | wrong/partial answer |
| q11 | What tool do I need to assemble the desk? | 1 | no | abstained on answerable |
| q12 | What does error code E02 mean on the desk? | 1 | If the desk stops moving or shows the error code E01, hold the down bu | wrong/partial answer |
| q13 | How do I reset the desk control box? | 1 | Do not raise the desk until the control box is connected and the desk  | wrong/partial answer |
| q14 | What is the maximum monitor weight for the monitor arm? | 1 | Ultrawide monitors over 34 inches require the heavy-duty arm. | wrong/partial answer |
| q18 | Is phone support available on weekends? | 1 | Support is available by chat and email weekdays 7 AM to 7 PM Mountain  | wrong/partial answer |
| q19 | My desk arrived damaged, what do I do? | 1 | no | abstained on answerable |
| q23 | Which way do I turn the tilt tension knob to make the chair firmer? | 1 | no | abstained on answerable |
| h02 | Is there a fee for faster delivery? | - | no | abstained on answerable |
| h03 | My login is locked, how long until I can try again? | - | no | abstained on answerable |
| h04 | Can I pay with a check? | - | Error E02 indicates a disconnected motor cable; check both leg cables. | wrong/partial answer |
| h05 | How many people are needed to put the desk together? | 1 | no | abstained on answerable |
| h06 | Can I use a gift card together with my credit card? | 2 | Lost gift cards can be reissued if the purchaser provides the original | wrong/partial answer |
| h07 | What is the heaviest screen the arm will hold? | 1 | no | abstained on answerable |
| h08 | Will you send a new part if my chair breaks under warranty? | 1 | no | abstained on answerable |
| h09 | Does deleting my account happen right away? | 3 | no | abstained on answerable |
| u05 | What is the return policy for orders placed in Canada? | - | Shipping addresses cannot be changed after an order is placed; cancel  | answered an unanswerable |

---

All documents, questions and numbers are synthetic. Results describe this harness only.
