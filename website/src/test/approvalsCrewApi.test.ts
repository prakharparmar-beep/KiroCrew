/**
 * The "Load data through the Crew API" preview (`crew_api_data`): where the
 * dashboard's list of pending tool approvals (`api.approvals`) is read from.
 *
 * Off is main: `GET /api/approvals`, with the same call. On, the list is each
 * pending approval's `background_request` from `GET /v1/crew/owner/approvals`,
 * every page of it; a caller that route refuses `owner_only` reads `/api/approvals`.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { api, __resetAuthRecoveryStateForTests } from '../api/client'
import { PREVIEW_CREW_API_DATA } from '../utils/previewFlags'
import { __resetErrorJournalForTests } from '../utils/errorReport'

const fetchMock = vi.fn()

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

const ownerOnly = () => json({
  error: { type: 'permission_error', code: 'owner_only', message: 'refused', param: null, request_id: 'req_1' },
}, 403)

const request = (id: string) => ({ id, instance: 'i-' + id, source: 'subagent', tool: 'fs_write', tool_input: 'a.txt', tool_purpose: '', slot: '', ts: 1 })

const row = (id: string, background: ReturnType<typeof request> | null) => ({
  id: 'apr_' + id.padStart(32, '0'), object: 'approval', namespace: 'default', conversation: null,
  state: 'pending', created_at: 1, background_request: background,
})

const urls = () => fetchMock.mock.calls.map(([url]) => String(url))

beforeEach(() => {
  __resetAuthRecoveryStateForTests()
  __resetErrorJournalForTests()
  fetchMock.mockReset()
  vi.stubGlobal('fetch', fetchMock)
})

afterEach(() => {
  localStorage.removeItem(PREVIEW_CREW_API_DATA)
})

describe('with the preview off', () => {
  it('reads /api/approvals as main does, with the same one-argument call', async () => {
    fetchMock.mockResolvedValue(json([request('a')]))
    expect(await api.approvals()).toEqual([request('a')])
    expect(fetchMock.mock.calls).toEqual([['/api/approvals']])
  })
})

describe('with the preview on', () => {
  beforeEach(() => localStorage.setItem(PREVIEW_CREW_API_DATA, '1'))

  it("lists each pending background approval's dashboard row, in order, from every page", async () => {
    fetchMock
      .mockResolvedValueOnce(json({ object: 'list', data: [row('1', request('a')), row('2', null)], first_id: 'x', last_id: row('2', null).id, has_more: true }))
      .mockResolvedValueOnce(json({ object: 'list', data: [row('3', request('b'))], first_id: 'y', last_id: row('3', null).id, has_more: false }))
    expect(await api.approvals()).toEqual([request('a'), request('b')])
    expect(urls()).toEqual([
      '/v1/crew/owner/approvals?state=pending&limit=100',
      `/v1/crew/owner/approvals?state=pending&limit=100&after=${row('2', null).id}`,
    ])
  })

  it('reads /api/approvals when the Owner route refuses the caller owner_only', async () => {
    fetchMock.mockResolvedValueOnce(ownerOnly()).mockResolvedValueOnce(json([request('a')]))
    expect(await api.approvals()).toEqual([request('a')])
    expect(urls()).toEqual(['/v1/crew/owner/approvals?state=pending&limit=100', '/api/approvals'])
  })

  it('reads /api/approvals when the Owner route cannot serve the list', async () => {
    fetchMock
      .mockResolvedValueOnce(json({ error: { type: 'server_error', code: 'instance_unavailable', message: 'x', param: null, request_id: 'r' } }, 503))
      .mockResolvedValueOnce(json([request('a')]))
    expect(await api.approvals()).toEqual([request('a')])
    expect(urls()).toEqual(['/v1/crew/owner/approvals?state=pending&limit=100', '/api/approvals'])
  })

  it('reads /api/approvals when a later page is refused, dropping the partial list', async () => {
    fetchMock
      .mockResolvedValueOnce(json({ object: 'list', data: [row('1', request('a'))], first_id: 'x', last_id: row('1', null).id, has_more: true }))
      .mockResolvedValueOnce(json({ error: { type: 'invalid_request_error', code: 'invalid_request', message: 'after names no approval in this list', param: null, request_id: 'r' } }, 400))
      .mockResolvedValueOnce(json([request('b')]))
    expect(await api.approvals()).toEqual([request('b')])
    expect(urls()[2]).toBe('/api/approvals')
  })
})
