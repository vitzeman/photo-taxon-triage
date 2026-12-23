export type QuestionType = "multilabel" | "choice" | "boolean" | "score";

export interface OptionSpec {
  id: string;
  description: string;
  threshold: number | null;
}

export interface ConditionSpec {
  all?: ConditionSpec[];
  any?: ConditionSpec[];
  not?: ConditionSpec;
  question?: string;
  equals?: string;
  not_equals?: string;
  in?: string[];
  not_in?: string[];
  contains_all?: string[];
  gte?: number;
  gt?: number;
  lte?: number;
  lt?: number;
}

export interface QuestionSpec {
  id: string;
  title: string;
  type: QuestionType;
  instructions: string;
  threshold: number | null;
  options: OptionSpec[];
  true_criteria: string | null;
  false_criteria: string | null;
  when?: ConditionSpec | null;
  when_description?: string | null;
  default_answer?: string[] | null;
  xmp_export?: boolean;
  xmp_rating?: boolean | null;
}

export interface TaxonomyResponse {
  version: string;
  name: string;
  description: string;
  state_prompt: string;
  default_threshold: number;
  content_hash: string;
  raw_yaml: string;
  questions: QuestionSpec[];
}

export interface AnswerDetail {
  answer_id: string;
  probability: number | null;
  ai_predicted: boolean;
  manual_action: "set" | "unset" | null;
  effective: boolean;
  threshold: number | null;
}

export interface EffectiveQuestionResult {
  question_id: string;
  title: string;
  question_type: QuestionType;
  effective_answers: string[];
  ai_answers: string[];
  has_override: boolean;
  confidence: number | null;
  answers: AnswerDetail[];
  skipped?: boolean;
  skip_reason?: string | null;
}

export interface ImageSummaryClassification {
  question_type: QuestionType;
  effective_answers: string[];
  has_override: boolean;
  confidence: number | null;
  skipped?: boolean;
  skip_reason?: string | null;
}

export interface ImageSummary {
  id: number;
  source: string;
  external_id: string | null;
  relative_path: string;
  filename: string;
  width: number;
  height: number;
  mime_type: string;
  status: "pending" | "classified" | "failed" | "missing";
  error_message: string | null;
  reviewed: boolean;
  model_name: string | null;
  taxonomy_hash: string | null;
  has_override: boolean;
  thumbnail_url: string;
  file_url: string;
  classifications: Record<string, ImageSummaryClassification>;
}

export interface ImageDetail {
  id: number;
  source: string;
  external_id: string | null;
  relative_path: string;
  filename: string;
  file_size: number;
  width: number;
  height: number;
  mime_type: string;
  sha256: string;
  sha1: string;
  status: "pending" | "classified" | "failed" | "missing";
  error_message: string | null;
  reviewed: boolean;
  model_name: string | null;
  taxonomy_hash: string | null;
  classified_at: string | null;
  created_at: string | null;
  updated_at: string | null;
  thumbnail_url: string;
  file_url: string;
  classifications: Record<string, EffectiveQuestionResult>;
}

export interface ImageListResponse {
  items: ImageSummary[];
  total: number;
  page: number;
  page_size: number;
  matching_ids: number[];
}

export interface JobError {
  path: string;
  error: string;
}

export interface JobRecord {
  id: number;
  job_type: "scan" | "classify";
  mode: string | null;
  question_ids?: string[] | null;
  status: "running" | "paused" | "cancelling" | "completed" | "cancelled" | "failed";
  total_items: number;
  processed_items: number;
  skipped_items: number;
  failed_items: number;
  current_item: string | null;
  errors: JobError[];
  elapsed_seconds: number | null;
  items_per_second: number | null;
  eta_seconds: number | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string | null;
}

export interface JobsResponse {
  active_job: JobRecord | null;
  jobs: JobRecord[];
}

export interface LibraryStats {
  total: number;
  pending: number;
  classified: number;
  failed: number;
  missing: number;
  reviewed: number;
  question_counts: Record<string, Record<string, number>>;
  question_missing_counts?: Record<string, number>;
  question_skipped_counts?: Record<string, number>;
}

export interface SavedDataset {
  dataset_id: string;
  db_path: string;
  size_bytes: number;
  updated_at: string;
  is_active: boolean;
  subpath?: string;
  source_dir?: string;
}

export interface DatasetInfo {
  id: string;
  subpath?: string;
  root_dir?: string;
  source_dir: string;
  database_url: string;
  custom_database_url: boolean;
  can_switch_folders?: boolean;
  images_dir_writable?: boolean;
  saved_datasets: SavedDataset[];
}

export interface FolderEntry {
  name: string;
  subpath: string;
  source_dir: string;
  dataset_id: string;
  has_saved_db: boolean;
  direct_image_count: number;
  has_subfolders: boolean;
  is_active: boolean;
}

export interface KnownSavedFolder {
  label: string;
  subpath: string;
  source_dir: string;
  dataset_id: string;
  direct_image_count: number;
  is_active: boolean;
}

export interface FolderBrowserResponse {
  root_dir: string;
  active_subpath: string;
  active_source_dir: string;
  active_dataset_id: string;
  current_parent: string;
  parent_subpath: string | null;
  current_source_dir: string;
  current_dataset_id: string;
  current_has_saved_db: boolean;
  current_direct_image_count: number;
  can_switch_folders: boolean;
  folders: FolderEntry[];
  known_saved_folders: KnownSavedFolder[];
}

export interface FolderSelectResponse {
  dataset: DatasetInfo;
  stats: LibraryStats;
  active_job: JobRecord | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  images_dir: string;
  images_dir_writable?: boolean;
  dataset?: DatasetInfo;
  taxonomy: {
    name: string;
    version: string;
    content_hash: string;
    question_count: number;
  };
  stats: LibraryStats;
  backend: {
    model: string;
    base_url: string;
    ok: boolean;
    model_ready: boolean;
    detail: string;
    available_models: string[];
  };
  active_job: JobRecord | null;
}

export interface XmpExportOptionsPayload {
  tag_prefix: string;
  only_reviewed: boolean;
  include_rating: boolean;
  overwrite: boolean;
}

export interface XmpWriteResponse {
  target_dir: string;
  total_candidates: number;
  written: number;
  merged: number;
  overwritten: number;
  skipped: number;
  errors: JobError[];
}

export type ClassifyMode =
  | "new_only"
  | "unreviewed"
  | "taxonomy_changed"
  | "failed_only"
  | "all";
