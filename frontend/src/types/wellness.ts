export type AdviceLevel = "good" | "notice" | "warning";
export type InputMode = "camera" | "video" | "mock";

export interface TimelinePoint {
  timestamp: number;
  time_label: string;
  wellness_score: number;
  stress_score: number;
  fatigue_score: number;
  emotion: string;
}

export interface AdviceCard {
  level: AdviceLevel;
  title: string;
  badge: string;
  summary: string;
  micro_decode: string;
  actions: string[];
  tcm_tip: string;
  voice_text: string;
  voice_key?: string;
}

export interface MicroExpressionEvent {
  timestamp: number;
  time_label: string;
  event_type: string;
  label_cn: string;
  duration_ms: number;
  intensity: number;
}

export interface PhysioMetrics {
  ear: number;
  mar: number;
  perclos: number;
  blink_rate: number;
  yawn_count: number;
  brow_tension: number;
  lip_tension: number;
  head_pitch: number;
  head_yaw: number;
  head_roll?: number;
  valence: number;
  arousal: number;
  micro_events_per_min: number;
  calibrated: boolean;
  calibration_progress: number;
  distance_ratio?: number;
  posture_status?: string;
}

export interface WellnessSnapshot {
  timestamp: number;
  wellness_score: number;
  stress_score: number;
  fatigue_score: number;
  fatigue_level: string;
  mood_state: string;
  dominant_emotion: string;
  dominant_emotion_cn: string;
  micro_expression_tag: string;
  face_detected: boolean;
  emotion_distribution: Record<string, number>;
  emotion_labels_cn?: Record<string, string>;
  timeline: TimelinePoint[];
  advice: AdviceCard;
  sample_count: number;
  fps: number;
  inference_ms: number;
  source_name: string;
  backend_name: string;
  scenario: string;
  privacy_mode: string;
  physio: PhysioMetrics;
  recent_micro_events: MicroExpressionEvent[];
  calibrated: boolean;
  calibration_progress: number;
  input_mode: InputMode;
  available_videos: string[];
  active_video: string;
  tts_enabled: boolean;
  tts_backend: string;
  voice_event_id: number;
  voice_event_text: string;
  voice_key?: string;
  voice_local_played?: boolean;
}

export interface HealthReport {
  generated_at: string;
  duration_seconds: number;
  sample_count: number;
  mode: string;
  mode_label?: string;
  overall_score: number;
  headline: string;
  summary: string;
  key_findings: string[];
  recommendations: string[];
}

export type ConnectionMode = "live" | "polling" | "reconnecting";
