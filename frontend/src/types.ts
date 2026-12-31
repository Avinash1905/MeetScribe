export type ActionStatus = "open" | "in_progress" | "done" | "cancelled";
export type Priority = "low" | "medium" | "high";
export type ExportFormat = "json" | "vtt" | "srt" | "md";

export interface Meeting {
  id: string;
  title: string;
  status: string;
  created_at: string;
  scheduled_at?: string | null;
  duration_seconds: number;
  participants: string[];
  tags: string[];
  language: string;
  audio_filename?: string | null;
  audio_bytes: number;
  segment_count: number;
}

export interface MeetingListResponse {
  items: Meeting[];
  total: number;
}

export interface CreateMeetingPayload {
  title: string;
  participants?: string[];
  tags?: string[];
  language?: string;
}

export interface UploadAudioPayload {
  filename: string;
  content_type?: string;
  size_bytes?: number;
  duration_seconds?: number;
  transcript_text?: string;
}

export interface UploadAudioResponse {
  meeting_id: string;
  audio_filename: string;
  size_bytes: number;
  status: string;
  segments_created: number;
}

export interface SpeakerSegment {
  id: string;
  speaker: string;
  start_ms: number;
  end_ms: number;
  text: string;
  confidence: number;
}

export interface TranscriptResponse {
  meeting_id: string;
  segments: SpeakerSegment[];
  full_text: string;
  word_count: number;
}

export interface SpeakerStat {
  speaker: string;
  segment_count: number;
  word_count: number;
  talk_time_ms: number;
  talk_time_pct: number;
}

export interface SpeakerStatsResponse {
  meeting_id: string;
  total_talk_time_ms: number;
  speakers: SpeakerStat[];
}

export interface TopicItem {
  label: string;
  score: number;
  keywords: string[];
  segment_ids: string[];
}

export interface SummaryResponse {
  meeting_id: string;
  overview: string;
  key_points: string[];
  decisions: string[];
  topics: TopicItem[];
  generated_at: string;
}

export interface ActionItem {
  id: string;
  meeting_id: string;
  title: string;
  owner: string;
  due_date?: string | null;
  priority: Priority;
  status: ActionStatus;
  source_segment_id?: string | null;
  created_at: string;
}

export interface ActionItemListResponse {
  items: ActionItem[];
  total: number;
}

export interface SearchHit {
  meeting_id: string;
  meeting_title: string;
  segment_id: string;
  speaker: string;
  start_ms: number;
  snippet: string;
  score: number;
}

export interface SearchResponse {
  query: string;
  hits: SearchHit[];
  total: number;
}
