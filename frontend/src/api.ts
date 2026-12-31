import type {
  ActionItem,
  ActionItemListResponse,
  ActionStatus,
  CreateMeetingPayload,
  ExportFormat,
  Meeting,
  MeetingListResponse,
  Priority,
  SearchResponse,
  SpeakerStatsResponse,
  SummaryResponse,
  TranscriptResponse,
  UploadAudioPayload,
  UploadAudioResponse,
} from "./types";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export interface MeetScribeApiOptions {
  baseUrl?: string;
  apiKey?: string;
  fetchImpl?: typeof fetch;
}

export class MeetScribeApi {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: MeetScribeApiOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "").replace(/\/+$/, "");
    this.apiKey = options.apiKey;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
      ...(init.headers as Record<string, string> | undefined),
    };
    if (this.apiKey) {
      headers["X-API-Key"] = this.apiKey;
    }
    const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    });
    if (!response.ok) {
      const text = await response.text();
      throw new ApiError(text || `Request failed with status ${response.status}`, response.status);
    }
    return (await response.json()) as T;
  }

  listMeetings(tag?: string): Promise<MeetingListResponse> {
    const query = tag ? `?tag=${encodeURIComponent(tag)}` : "";
    return this.request<MeetingListResponse>(`/api/v1/meetings${query}`);
  }

  createMeeting(payload: CreateMeetingPayload): Promise<Meeting> {
    return this.request<Meeting>("/api/v1/meetings", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  getMeeting(meetingId: string): Promise<Meeting> {
    return this.request<Meeting>(`/api/v1/meetings/${encodeURIComponent(meetingId)}`);
  }

  uploadAudio(meetingId: string, payload: UploadAudioPayload): Promise<UploadAudioResponse> {
    return this.request<UploadAudioResponse>(
      `/api/v1/meetings/${encodeURIComponent(meetingId)}/audio`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    );
  }

  getTranscript(meetingId: string): Promise<TranscriptResponse> {
    return this.request<TranscriptResponse>(
      `/api/v1/meetings/${encodeURIComponent(meetingId)}/transcript`
    );
  }

  exportTranscript(meetingId: string, format: ExportFormat = "vtt"): Promise<{ content: string; format: string }> {
    return this.request(
      `/api/v1/meetings/${encodeURIComponent(meetingId)}/export?format=${encodeURIComponent(format)}`
    );
  }

  getSummary(meetingId: string, regenerate = false): Promise<SummaryResponse> {
    return this.request<SummaryResponse>(
      `/api/v1/meetings/${encodeURIComponent(meetingId)}/summary`,
      { method: regenerate ? "POST" : "GET" }
    );
  }

  getSpeakerStats(meetingId: string): Promise<SpeakerStatsResponse> {
    return this.request<SpeakerStatsResponse>(
      `/api/v1/meetings/${encodeURIComponent(meetingId)}/speakers`
    );
  }

  listActionItems(meetingId?: string, status?: ActionStatus): Promise<ActionItemListResponse> {
    const params = new URLSearchParams();
    if (meetingId) params.set("meeting_id", meetingId);
    if (status) params.set("status", status);
    const qs = params.toString();
    return this.request<ActionItemListResponse>(`/api/v1/actions${qs ? `?${qs}` : ""}`);
  }

  createActionItem(payload: {
    meeting_id: string;
    title: string;
    owner?: string;
    priority?: Priority;
  }): Promise<ActionItem> {
    return this.request<ActionItem>("/api/v1/actions", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  updateActionItem(itemId: string, updates: Partial<Pick<ActionItem, "status" | "owner" | "priority" | "title">>): Promise<ActionItem> {
    return this.request<ActionItem>(`/api/v1/actions/${encodeURIComponent(itemId)}`, {
      method: "PATCH",
      body: JSON.stringify(updates),
    });
  }

  search(query: string, limit = 10): Promise<SearchResponse> {
    return this.request<SearchResponse>("/api/v1/search", {
      method: "POST",
      body: JSON.stringify({ query, limit }),
    });
  }
}

export const defaultApi = new MeetScribeApi();
