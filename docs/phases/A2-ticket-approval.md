# A2 walkthrough: typed answers and ticket approval

A2 is three pull requests. Read them in order.

## Part 1: Typed answers

**Files:** `graph/state.py`, `graph/prompts.py`, `graph/nodes.py`

- **`CopilotAnswer`** holds the answer, a confidence level and an optional `SuggestedTicket`. Code can act on fields; it can't reliably act on prose.
- **Bad output keeps the answer.** If the reply isn't valid JSON, `answer_call()` keeps the text and marks it low confidence. Routing and grading fall back to a safe default instead, because there is no useful text to keep.
- **Confidence is the model's own opinion.** It hasn't been calibrated, so nothing branches on it.

## Part 2: Pause for approval

**Files:** `tickets.py`, `graph/nodes.py`, `graph/builder.py`, `tests/test_tickets.py`

- **`interrupt()`** stops the graph and saves its state. `Command(resume=...)` continues it with the person's decision.
- **A resumed node runs again from its first line.** Anything before `interrupt()` happens twice. So `request_approval` only asks, and `create_ticket` is a separate node.
- **Idempotency key.** Each question has its own thread, and the thread ID is the ticket's key. If filing succeeds but the reply is lost, a retry returns the same ticket.
- **Rejecting is the default.** Only an explicit `True` files a ticket.
- **Retry after a failure.** If the service desk is down, the approval is already saved. Approving again continues from `create_ticket`.

## Part 3: Postgres and the approve endpoint

**Files:** `checkpoint.py`, `docker-compose.yml`, `api/app.py`, `web/static/js/app.js`, `tests/test_checkpoint.py`

- **Why Postgres?** Approval can take hours. In memory, a restart loses every paused run.
- **The restart test** pauses a run, closes everything, builds a new graph on the same database and approves it.
- **Status codes:** 404 for an unknown run, 409 for a ticket already decided, 502 when filing failed and can be retried.
- **Audit trail:** `proposed`, then `approved` and `created`, or `rejected`. Failed attempts are recorded as `filing_failed`.

**Try it**

1. Run `docker compose up -d --wait` and set `DATABASE_URL` in `.env`.
2. Ask "My laptop won't boot, the screen stays black."
3. Restart the server, then click Approve in the page you left open.

## Known limits

- **No login.** Anyone holding the `thread_id` can decide, and the approver isn't recorded.
- **Refreshing the page loses the buttons.** The run is still paused; there is no list of pending tickets yet.
- **Checkpoints are never deleted.** They contain users' questions, so a real deployment needs a retention rule.
