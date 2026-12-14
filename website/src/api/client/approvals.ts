/**
 * Human-in-the-loop requests: pending tool approvals and their resolution,
 * and agent question cards (rehydrate, answer, dismiss).
 */

import type { ClientTransport } from './transport'
import type { ApprovalTarget } from '../../types'
import { mintResponseId } from '../../components/chat-input/sharedDecision'
import { PREVIEW_CREW_API_DATA, readPreviewFlag } from '../../utils/previewFlags'

type PendingQuestion = {
  ask_id?: string
  card_id?: string
  native?: boolean
  slot: string
  questions: {
    question: string
    header?: string
    multiSelect?: boolean
    choicesOnly?: boolean
    options: { label: string; description?: string }[]
  }[]
  ts?: number
}

export type PendingQuestions = PendingQuestion[] & {
  resolved?: Record<string, string>
}

/** The route that decides the one request *target* names, without its query: a
 *  coordinator request's decide route (its slot and instance ride the query), or
 *  a native request's slot approve route. The path a permission check reads
 *  before the decide is sent (`app-sdk/hostSessions.ts`). */
export function decideApprovalPath(target: ApprovalTarget, action: 'approve' | 'reject' | 'reject_once'): string {
  return target.origin === 'coordinator'
    ? '/api/approvals/' + encodeURIComponent(target.id) + '/' + action
    : '/api/chat/slots/' + encodeURIComponent(target.slot) + '/approve'
}

/** One pending background approval as `GET /api/approvals` lists it. */
export type PendingApproval = { id: string; instance?: string; source?: string; tool?: string; tool_input?: string; tool_purpose?: string; tool_call_id?: string; aws_first_use?: string; soft_confirm?: string; soft_confirm_why?: string; slot?: string; ts?: number; run_task_id?: string; task_index?: number }

/** The Crew API's Owner approvals route, one page as large as it serves. */
export const OWNER_APPROVALS_PATH = '/v1/crew/owner/approvals'
const OWNER_APPROVALS_LIMIT = '100'
// shortcut: a pending list longer than this many pages is cut short; page on if one ever is.
const OWNER_APPROVALS_MAX_PAGES = 20

type OwnerApprovalPage = { data: { background_request?: PendingApproval | null }[]; has_more: boolean; last_id: string | null }

export function createApprovalsEndpoints({ post, j, jfetch: fetch }: ClientTransport) {
  /** `GET /api/approvals`'s list, read from the Owner approvals route: each pending
   *  approval's `background_request`, which is that list's row. When any page is not
   *  served (`owner_only` for a teammate, a record file that cannot be read, a page
   *  whose `after` ended meanwhile, a relayed pane), the list is read from
   *  `/api/approvals` instead, which judges the caller itself. */
  const ownerApprovals = async (): Promise<PendingApproval[]> => {
    const out: PendingApproval[] = []
    let after: string | null = null
    for (let page = 0; page < OWNER_APPROVALS_MAX_PAGES; page++) {
      const query = new URLSearchParams({ state: 'pending', limit: OWNER_APPROVALS_LIMIT })
      if (after) query.set('after', after)
      const r = await fetch(OWNER_APPROVALS_PATH + '?' + query)
      if (!r.ok) return fetch('/api/approvals').then(j)
      const body = (await j(r)) as OwnerApprovalPage
      for (const row of body.data) if (row.background_request) out.push(row.background_request)
      if (!body.has_more || !body.last_id) break
      after = body.last_id
    }
    return out
  }
  const requests = {
    /** Pending background approvals. With the `crew_api_data` preview on they come
     *  from the Crew API's Owner route; off, from `GET /api/approvals` as before. */
    approvals: (): Promise<PendingApproval[]> =>
      readPreviewFlag(PREVIEW_CREW_API_DATA) ? ownerApprovals() : fetch('/api/approvals').then(j),
    /** Decide the one request *target* names (see types/approvalTarget). This
     *  is the dashboard client's only decide: there is no bare-id one, because
     *  an approval id recurs and names no request by itself
     *  (`approvalBareIdGuard.test.ts` fails if one comes back). A
     *  coordinator target goes to the decide route bound to its slot and
     *  instance (minted per record, so it already names what the record
     *  gates); a native one to its slot's approve route bound to the row's
     *  mid. Either is refused once another request holds the id. `responseId`
     *  (minted here when the caller passes none) names one click, so the server replays a retry of it and answers a
     *  different collaborator's later click with the winner (409). */
    decideApproval: (target: ApprovalTarget, action: 'approve' | 'reject' | 'reject_once', responseId: string = mintResponseId()) => target.origin === 'coordinator'
      ? post(decideApprovalPath(target, action) + '?'
        + new URLSearchParams({ origin: 'coordinator', slot: target.slot, instance: target.instance }), { response_id: responseId }).then(j)
      : post(decideApprovalPath(target, action), {
        action: action === 'approve' ? 'approved' : action === 'reject_once' ? 'rejected_once' : 'rejected',
        origin: 'native', request_id: target.id, request_mid: target.mid,
        response_id: responseId,
      }).then(j),
    /** Question cards still awaiting an answer, for rehydration after a reload or
     *  websocket reconnect (`question_card` is a one-shot broadcast). A blocking
     *  ask carries `ask_id`; a stateless card carries `card_id` instead, and
     *  `native` when it is kiro-cli's mid-turn `AskUserQuestion` card (whose
     *  answer steers into the live turn). */
    pendingQuestions: async (): Promise<PendingQuestions> => {
      const response = await fetch('/api/ask-question/pending').then(j) as
        | PendingQuestion[]
        | { pending?: PendingQuestion[]; resolved?: Record<string, string> }
      if (Array.isArray(response)) return response
      return Object.assign(response.pending ?? [], {
        resolved: response.resolved ?? {},
      })
    },
    /** Resolve a pending agent question that carries an `ask_id` — a server-side
     *  wait opened by the MCP `ask_question` tool (whose tool call is blocked on
     *  it, so the answers become its tool result) or by `POST /api/ask-question`.
     *  Pass no answers to dismiss; `reason: 'composer'` says the user answered in
     *  the chat composer instead, so the agent reads their next message rather
     *  than treating the question as declined. */
    answerQuestion: (askId: string, answers?: Record<string, string>, reason?: 'composer' | 'queued') =>
      post('/api/ask-question/' + encodeURIComponent(askId) + '/answer',
        answers ? { answers } : reason ? { dismissed: true, reason } : { dismissed: true }).then(j),
    /** Retire the slot's needs-input status for a STATELESS card (no `ask_id`),
     *  which blocks nothing and is otherwise removed client-side only — leaving
     *  the sidebar and sessions board claiming the agent is still waiting.
     *  `cardId` is the server-minted identity from the `question_card` payload:
     *  the dismissal is a round-trip, so a newer card can replace this one before
     *  it lands, and the server refuses rather than retiring the wrong ask. */
    dismissQuestionCard: (slot: string, cardId: string) =>
      post('/api/ask-question/dismiss', { slot, card_id: cardId }).then(j),
  }

  return { requests }
}
