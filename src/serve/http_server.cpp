#include "serve/http_server.h"

#include "artifact/host_weight_evictor.h"
#include "ninfer/runtime_knobs.h"
#include "ninfer/workload_fingerprint.h"
#include "serve/atlas_admin_http.h"
#include "serve/atlas_agent_http.h"
#include "serve/openai_chat.h"
#include "serve/systemone_transport.h"
#include "serve/slot_files.h"

#include "core/gpu_telemetry.h"
#include "product/logging/logging.h"
#include "serve/anthropic_messages.h"
#include "serve/http_transport.h"
#include "serve/mcp_proxy.h"
#include "serve/openai_common.h"
#include "serve/request_log.h"
#include "serve/webui.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

constexpr std::string_view kCorsAllowedHeaders =
    "Authorization, Content-Type, X-API-Key, X-Atlas-Admin-Token, X-Atlas-Rsi-Probe, "
    "anthropic-version, anthropic-beta, anthropic-user-profile-id";

// API routes keep their own 404s. Every other GET path belongs to the WebUI, whose client-side
// router owns paths the server has no file for.
bool is_api_path(std::string_view path) {
    return path == "/v1" || path.starts_with("/v1/") || path == "/health" || path == "/metrics" ||
           path == "/stats" || path == "/slots" || path == "/props" || path == "/models" ||
           path.starts_with("/models/") || path == "/completion" || path == "/completions" ||
           path == "/tokenize" || path == "/detokenize" || path == "/apply-template" ||
           path == "/rerank" || path == "/reranking" || path == kMcpProxyPath;
}


void write_exception(httplib::Response& res, const std::exception& ex) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = ex.what();
    write_openai_error(res, error);
}

bool is_anthropic_path(std::string_view path) {
    return canonical_api_path(path).starts_with("/v1/messages");
}

bool is_openai_path(std::string_view path) {
    return path.starts_with("/v1/") && !is_anthropic_path(path);
}

void ensure_openai_request_id(const httplib::Request& request, httplib::Response& response) {
    if (is_openai_path(request.path) && !response.has_header("x-request-id")) {
        response.set_header("x-request-id", new_openai_request_id());
    }
}

// A plain-handler route has its body read by dispatch_request() through Server::read_content,
// which rejects any application/x-www-form-urlencoded body larger than 8 KiB (httplib's
// CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH) with a 413 that ignores --max-request-mib --
// and `curl -d` sends JSON with that content type. The check runs before any handler, so no route
// can correct it. The content-reader route form reads through read_content_core, which enforces
// only the configured payload limit; buffering the body here keeps a 413 meaning exactly "the raw
// request body exceeds --max-request-mib".
void buffer_request_body(const httplib::Request& request, httplib::Response& response,
                         const httplib::ContentReader& content_reader,
                         const httplib::Server::Handler& handler) {
    httplib::Request buffered = request;
    buffered.body.clear();
    const bool complete = content_reader([&](const char* data, std::size_t length) {
        buffered.body.append(data, length);
        return true;
    });
    // An aborted read already carries httplib's own status (413 for the payload limit); the
    // unrendered-error handler renders its documented envelope.
    if (!complete) { return; }
    handler(buffered, response);
}

ThroughputReport make_throughput_report(const ninfer::RuntimeStats& previous,
                                        const ninfer::RuntimeStats& current,
                                        double interval_seconds) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .previous          = previous,
        .current           = current,
    };
}

bool report_has_activity(const ThroughputReport& report) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.current.running_requests != 0 ||
           report.current.waiting_requests != 0 || report.current.materializing_requests != 0 ||
           report.current.capture_pending_requests != 0 ||
           report.current.terminal_pending_requests != 0 ||
           report.current.active_captures_completed != report.previous.active_captures_completed ||
           report.current.active_captures_aborted != report.previous.active_captures_aborted ||
           report.current.root_selections != report.previous.root_selections ||
           report.current.private_endpoint_selections !=
               report.previous.private_endpoint_selections ||
           report.current.private_turn_closure_selections !=
               report.previous.private_turn_closure_selections ||
           report.current.private_response_replay_selections !=
               report.previous.private_response_replay_selections ||
           report.current.private_long_anchor_selections !=
               report.previous.private_long_anchor_selections ||
           report.current.shared_stable_prefix_selections !=
               report.previous.shared_stable_prefix_selections ||
           report.current.state_moves != report.previous.state_moves ||
           report.current.state_forks != report.previous.state_forks ||
           report.current.state_restores != report.previous.state_restores ||
           report.current.state_d2h_count != report.previous.state_d2h_count ||
           report.current.state_h2d_count != report.previous.state_h2d_count ||
           report.current.state_d2d_count != report.previous.state_d2d_count ||
           report.current.main_kv_d2h_pages != report.previous.main_kv_d2h_pages ||
           report.current.main_kv_h2d_pages != report.previous.main_kv_h2d_pages ||
           report.current.main_kv_d2d_pages != report.previous.main_kv_d2d_pages ||
           report.current.backend_kv_d2h_pages != report.previous.backend_kv_d2h_pages ||
           report.current.backend_kv_h2d_pages != report.previous.backend_kv_h2d_pages ||
           report.current.backend_kv_d2d_pages != report.previous.backend_kv_d2d_pages ||
           report.current.pressure_spill_pages != report.previous.pressure_spill_pages ||
           report.current.partial_tail_cow_pages != report.previous.partial_tail_cow_pages ||
           report.current.pressure_private_owners_degraded !=
               report.previous.pressure_private_owners_degraded ||
           report.current.pressure_private_owners_demoted !=
               report.previous.pressure_private_owners_demoted ||
           report.current.pressure_private_owners_evicted !=
               report.previous.pressure_private_owners_evicted ||
           report.current.pressure_shared_owners_degraded !=
               report.previous.pressure_shared_owners_degraded ||
           report.current.pressure_shared_owners_evicted !=
               report.previous.pressure_shared_owners_evicted ||
           report.current.pressure_checkpoints_dropped !=
               report.previous.pressure_checkpoints_dropped ||
           report.current.pressure_searches != report.previous.pressure_searches ||
           report.current.pressure_search_budget_exhaustions !=
               report.previous.pressure_search_budget_exhaustions ||
           report.current.pressure_maximal_fallback_selections !=
               report.previous.pressure_maximal_fallback_selections ||
           report.current.historical_fork_hits != report.previous.historical_fork_hits ||
           report.current.engine_recoveries != report.previous.engine_recoveries ||
           report.current.device_state_occupied_slots !=
               report.previous.device_state_occupied_slots ||
           report.current.host_state_occupied_slots != report.previous.host_state_occupied_slots ||
           report.current.device_main_kv_occupied_pages !=
               report.previous.device_main_kv_occupied_pages ||
           report.current.device_kv_occupied_tokens != report.previous.device_kv_occupied_tokens ||
           report.current.device_main_kv_lease_pages !=
               report.previous.device_main_kv_lease_pages ||
           report.current.device_backend_kv_occupied_pages !=
               report.previous.device_backend_kv_occupied_pages ||
           report.current.device_backend_kv_lease_pages !=
               report.previous.device_backend_kv_lease_pages ||
           report.current.host_kv_occupied_bytes != report.previous.host_kv_occupied_bytes ||
           report.current.shared_active_references != report.previous.shared_active_references ||
           report.current.host_work.engine_boundary_ns !=
               report.previous.host_work.engine_boundary_ns ||
           report.current.host_work.program_submit_ns !=
               report.previous.host_work.program_submit_ns ||
           report.current.host_work.program_post_ns != report.previous.host_work.program_post_ns ||
           report.current.host_work.engine_commit_output_ns !=
               report.previous.host_work.engine_commit_output_ns ||
           report.current.host_work.engine_maintenance_ns !=
               report.previous.host_work.engine_maintenance_ns ||
           report.current.host_work.device_wait_ns != report.previous.host_work.device_wait_ns;
}

const char* endpoint_name(std::string_view request_path) noexcept {
    const std::string_view path = canonical_api_path(request_path);
    if (path == "/v1/chat/completions") { return "openai_chat_completions"; }
    if (path == "/v1/completions") { return "openai_completions"; }
    if (path == "/completion" || path == "/completions") { return "llamacpp_completion"; }
    if (path == "/tokenize" || path == "/detokenize" || path == "/apply-template") {
        return "llamacpp_tokenizer";
    }
    if (path == "/rerank" || path == "/reranking" || path == "/v1/rerank" ||
        path == "/v1/reranking") {
        return "rerank";
    }
    if (path == "/v1/systemone") { return "systemone"; }
    if (path == "/v1/decisions") { return "openai_decisions"; }
    if (path == "/v1/responses") { return "openai_responses"; }
    if (path == "/v1/responses/input_tokens") { return "openai_responses_input_tokens"; }
    if (path == "/v1/messages") { return "anthropic_messages"; }
    if (path == "/v1/messages/count_tokens") { return "anthropic_count_tokens"; }
    if (path == "/v1/answer_now") { return "answer_now"; }
    if (path == "/v1/load") { return "load"; }
    if (path == "/v1/cache/clear") { return "cache_clear"; }
    if (path == "/stats") { return "stats"; }
    if (path == "/slots" || path.starts_with("/slots/")) { return "slots"; }
    if (path == "/shutdown") { return "shutdown"; }
    if (path == "/models" || path.starts_with("/models/")) { return "models"; }
    return "http_route";
}

std::string response_request_id(const httplib::Response& response) {
    if (response.has_header("x-request-id")) { return response.get_header_value("x-request-id"); }
    if (response.has_header("request-id")) { return response.get_header_value("request-id"); }
    return {};
}

} // namespace

void HttpServer::offer_answer_now(GenerationRequest& generation) {
    generation.answer_now = std::make_shared<ninfer::AnswerNowSignal>();
}

void HttpServer::enroll_answer_now(PreparedRequest& prepared, const GenerationRequest& generation,
                                   const httplib::Response& res) {
    prepared.answer_now_enrollment =
        answer_now_.enroll(response_request_id(res), generation.answer_now);
}

// POST /v1/answer_now {"request_id": ...}: the reply with that response request id closes its
// reasoning at the end of its next round and answers in the same response.
void HttpServer::handle_answer_now(const httplib::Request& req, httplib::Response& res) {
    std::string id;
    try {
        const auto body = parse_json_body(req);
        const auto found = body.find("request_id");
        if (found == body.end() || !found->is_string() || found->get<std::string>().empty()) {
            ApiError error;
            error.param   = "request_id";
            error.message = "request_id must be the non-empty x-request-id or request-id of a "
                            "running reply";
            throw ApiException(error);
        }
        id = found->get<std::string>();
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }
    ApiError error;
    switch (answer_now_.request(id)) {
    case AnswerNowRegistry::Outcome::Accepted:
        res.set_content(nlohmann::json{{"request_id", id}, {"status", "accepted"}}.dump(),
                        kJsonType);
        return;
    case AnswerNowRegistry::Outcome::Answering:
        error.status  = 409;
        error.code    = "already_answering";
        error.message = "the reply is past its reasoning or does not reason";
        break;
    case AnswerNowRegistry::Outcome::Unknown:
        error.status  = 404;
        error.type    = "not_found_error";
        error.code    = "request_not_found";
        error.message = "no running reply has this request id";
        break;
    }
    error.param = "request_id";
    write_openai_error(res, error);
}

bool requires_api_key(const std::string& api_key, bool webui_enabled,
                      const httplib::Request& request) {
    return !api_key.empty() && request.path != "/health" && request.method != "OPTIONS" &&
           !(webui_enabled && request.method == "GET" && !is_api_path(request.path));
}

namespace {

void set_retry_after(httplib::Response& response, const ApiError& error) {
    if (error.retry_after_seconds == 0) { return; }
    response.headers.erase("Retry-After");
    response.set_header("Retry-After", std::to_string(error.retry_after_seconds));
}

} // namespace

void write_openai_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    set_retry_after(response, error);
    response.set_content(make_error_body(error), kJsonType);
}

void write_anthropic_error(httplib::Response& response, const ApiError& api_error,
                           const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    response.status      = error.status;
    set_retry_after(response, error);
    response.headers.erase("request-id");
    response.set_header("request-id", request_id);
    response.set_content(make_anthropic_error_body(error, request_id), kJsonType);
}

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    ensure_openai_request_id(request, response);
    if (!response.body.empty()) { return httplib::Server::HandlerResponse::Unhandled; }

    ApiError error;
    if (response.status == 413) {
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit of " +
                        std::to_string(options.max_request_bytes) + " bytes";
    } else if (response.status == 404 && is_anthropic_path(request.path)) {
        error.status  = 404;
        error.code    = "not_found";
        error.message = "requested Anthropic resource was not found";
    } else {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    if (is_anthropic_path(request.path)) {
        write_anthropic_error(response, error, new_anthropic_request_id());
    } else {
        write_openai_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

std::string api_route_pattern(std::string_view endpoint) {
    return "(?:/v1)?/v1" + std::string(endpoint);
}

std::string_view canonical_api_path(std::string_view path) noexcept {
    constexpr std::string_view kVersion = "/v1";
    if (path.starts_with("/v1/v1/")) { path.remove_prefix(kVersion.size()); }
    return path;
}

bool matches_bearer_credential(std::string_view authorization, std::string_view api_key) noexcept {
    if (api_key.empty()) { return false; }
    const auto is_whitespace = [](char value) { return value == ' ' || value == '\t'; };
    const auto ascii_equal   = [](char lhs, char rhs) {
        if (lhs >= 'A' && lhs <= 'Z') { lhs = static_cast<char>(lhs - 'A' + 'a'); }
        if (rhs >= 'A' && rhs <= 'Z') { rhs = static_cast<char>(rhs - 'A' + 'a'); }
        return lhs == rhs;
    };

    std::size_t position = 0;
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    constexpr std::string_view scheme = "Bearer";
    if (authorization.size() - position < scheme.size()) { return false; }
    for (std::size_t index = 0; index < scheme.size(); ++index) {
        if (!ascii_equal(authorization[position + index], scheme[index])) { return false; }
    }
    position += scheme.size();
    if (position == authorization.size() || !is_whitespace(authorization[position])) {
        return false;
    }
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    std::size_t end = authorization.size();
    while (end > position && is_whitespace(authorization[end - 1])) { --end; }
    return authorization.substr(position, end - position) == api_key;
}

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
                       std::shared_ptr<product::TerminalPanel> panel)
    : options_(std::move(options)), openai_responses_store_(options_.response_store_max_records,
                                                            options_.response_store_max_bytes),
      operational_log_(logger),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path, std::move(logger),
                     static_cast<std::uint64_t>(options_.request_log_max_mib) << 20U,
                     options_.request_log_keep),
      decision_budget_(options_.decision_max_cot_share, options_.decision_cot_window) {
    if (options_.log_stats_panel && panel != nullptr && panel->enabled()) {
        console_stats_ = std::make_unique<ConsoleStatsPanel>(std::move(panel));
    }
    // cpp-httplib is thread-per-connection: a worker is held for a connection's whole
    // life, including the idle keep-alive window between requests. Sizing the pool to the
    // request-lifetime capacity alone lets idle pooled connections occupy every worker, at
    // which point a C8 server accepts and runs requests strictly one at a time. Base
    // workers cover the admissible request capacity; the headroom is grown on demand for
    // connections that are merely open, and those dynamic workers retire once idle.
    constexpr std::size_t kKeepAliveWorkerHeadroom = 64;
    const std::size_t request_workers =
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests + 1;
    const std::size_t worker_limit = request_workers + kKeepAliveWorkerHeadroom;
    server_.new_task_queue         = [request_workers, worker_limit] {
        return new httplib::ThreadPool(request_workers, worker_limit, worker_limit);
    };
    server_.set_tcp_nodelay(true);
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
    if (effective_admin_port() != 0) { register_stats_routes(); }
    log_atlas_startup_truth_table(options_, logger);
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, RequestLogContext context)
    : owner_(&owner), context_(std::move(context)) {
    owner_->record_request_start(context_);
}

bool HttpServer::RequestLifecycle::claim(State terminal) noexcept {
    State expected = State::Pending;
    return state_.compare_exchange_strong(expected, terminal, std::memory_order_acq_rel);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (claim(State::Done)) { owner_->record_request_done(context_, outcome); }
}

void HttpServer::RequestLifecycle::failure(const RequestFailure& failure) {
    if (claim(State::Error)) { owner_->record_request_failure(context_, failure); }
}

void HttpServer::RequestLifecycle::response_failure(const RequestFailure& failure) {
    owner_->record_response_failure(context_.id, failure);
}

std::shared_ptr<HttpServer::RequestLifecycle> HttpServer::begin_request(RequestLogContext context) {
    return std::make_shared<RequestLifecycle>(*this, std::move(context));
}

void HttpServer::record_request_start(const RequestLogContext& context) {
    request_jsonl_.write_request_start(context);
    operational_log_.request_start(context);
    active_http_requests_.fetch_add(1, std::memory_order_relaxed);
    if (!context.is_rsi_probe) {
        const std::uint32_t fg_conc =
            foreground_active_requests_.fetch_add(1, std::memory_order_relaxed) + 1U;
        ninfer::record_workload_request_admitted(fg_conc);
        foreground_preempt_.notify();
    }
}

void HttpServer::record_request_rejected(const RequestRejectionLogContext& context) {
    request_jsonl_.write_request_rejected(context);
    metrics_.record_rejection();
    operational_log_.request_rejected(context);
    if (console_stats_) {
        console_stats_->request_rejected(
            make_request_failure(RequestFailurePhase::Prepare, context.error));
    }
    if (!context.is_rsi_probe) {
        ninfer::record_workload_request_rejected(context.error.code == "context_length_exceeded");
    }
}

void HttpServer::record_request_done(const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    request_jsonl_.write_request_done(context, outcome);
    metrics_.record_done(outcome);
    operational_log_.request_done(context, outcome);
    if (console_stats_) { console_stats_->request_done(outcome); }
    std::uint32_t prev = active_http_requests_.load(std::memory_order_relaxed);
    while (prev > 0U &&
           !active_http_requests_.compare_exchange_weak(prev, prev - 1U,
                                                        std::memory_order_relaxed)) {}
    if (!context.is_rsi_probe) {
        std::uint32_t fg_prev = foreground_active_requests_.load(std::memory_order_relaxed);
        while (fg_prev > 0U &&
               !foreground_active_requests_.compare_exchange_weak(fg_prev, fg_prev - 1U,
                                                                  std::memory_order_relaxed)) {}
        ninfer::WorkloadRequestSample sample;
        sample.prompt_tokens        = static_cast<std::uint32_t>(std::max(0, outcome.prompt_tokens));
        sample.reused_prompt_tokens = outcome.metrics.prefix_cache_hit_tokens;
        sample.output_tokens     = static_cast<std::uint32_t>(std::max(0, outcome.completion_tokens));
        sample.reasoning_tokens  = static_cast<std::uint32_t>(std::max(0, outcome.reasoning_tokens));
        sample.concurrent_active = std::max<std::uint32_t>(1U, fg_prev);
        sample.ttft_ms           = outcome.metrics.ttft_seconds * 1000.0;
        sample.total_ms          = outcome.metrics.total_seconds * 1000.0;
        sample.has_tools         = (context.tool_count > 0 || context.has_tool_history);
        sample.produced_tool_calls = !outcome.tool_calls.empty();
        sample.cancelled           = (outcome.finish_reason == ninfer::FinishReason::Cancelled);
        sample.spec_proposed_tokens =
            outcome.metrics.speculative_draft_tokens + outcome.metrics.ngram_drafted_tokens;
        sample.spec_accepted_tokens =
            outcome.metrics.speculative_accepted_tokens + outcome.metrics.ngram_accepted_tokens;
        ninfer::record_workload_request_completed(sample);
    }
}

void HttpServer::record_request_failure(const RequestLogContext& context,
                                        const RequestFailure& failure) {
    request_jsonl_.write_request_error(context, failure.machine_message);
    metrics_.record_failure();
    operational_log_.request_failure(context, failure);
    if (console_stats_) { console_stats_->request_failure(failure); }
    std::uint32_t prev = active_http_requests_.load(std::memory_order_relaxed);
    while (prev > 0U &&
           !active_http_requests_.compare_exchange_weak(prev, prev - 1U,
                                                        std::memory_order_relaxed)) {}
    if (!context.is_rsi_probe) {
        std::uint32_t fg_prev = foreground_active_requests_.load(std::memory_order_relaxed);
        while (fg_prev > 0U &&
               !foreground_active_requests_.compare_exchange_weak(fg_prev, fg_prev - 1U,
                                                                  std::memory_order_relaxed)) {}
        ninfer::record_workload_request_failed();
    }
}

void HttpServer::record_response_failure(std::uint64_t request_id, const RequestFailure& failure) {
    operational_log_.response_failure(request_id, failure);
}

void HttpServer::record_throughput(const ThroughputReport& report) {
    request_jsonl_.write_throughput(report);
    operational_log_.throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock = std::chrono::steady_clock;

    // Each model's counters since the previous report. A model whose Engine changed (unloaded and
    // loaded again) starts over, since its counters did.
    struct Previous {
        const GenerationService* service = nullptr;
        ninfer::RuntimeStats stats;
        Clock::time_point time;
    };

    std::map<std::string, Previous> previous;
    const auto sample = [&](bool tail) {
        registry_->for_each_service([&](const std::string& id, GenerationService& service) {
            const ninfer::RuntimeStats current = service.runtime_stats();
            const Clock::time_point now        = Clock::now();
            auto found                         = previous.find(id);
            if (found == previous.end() || found->second.service != &service) {
                previous[id] = Previous{&service, current, now};
                return;
            }
            const ThroughputReport report = make_throughput_report(
                found->second.stats, current,
                std::chrono::duration<double>(now - found->second.time).count());
            if (report_has_activity(report)) {
                // The exact partial interval remains useful to measurement consumers. Pretty
                // throughput is a fixed-cadence operational record without an irregular tail.
                if (tail) {
                    request_jsonl_.write_throughput(report);
                } else {
                    record_throughput(report);
                }
            }
            if (!tail && console_stats_ && (public_model_id_.empty() || id == public_model_id_)) {
                console_stats_->runtime(current);
            }
            found->second = Previous{&service, current, now};
        });
    };
    sample(false);
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);
    Clock::time_point next_deadline = Clock::now() + interval;
    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_until(lock, next_deadline, [this] { return stats_stopping_; })) {
                break;
            }
        }
        sample(false);
        next_deadline += interval;
        const Clock::time_point after_write = Clock::now();
        if (next_deadline <= after_write) { next_deadline = after_write + interval; }
    }
    sample(true);
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

httplib::Server::HandlerResponse HttpServer::pre_route(const httplib::Request& req,
                                                       httplib::Response& res) const {
    ensure_openai_request_id(req, res);
    // Every response, the loading 503 and authentication failures included, so a caller can tell
    // which build answered without a credential.
    if (!options_.build_version.empty()) {
        res.set_header("X-NInfer-Version", options_.build_version);
    }
    if (!ready_.load(std::memory_order_acquire)) {
        if (req.path == "/healthz") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        // Runs for every route, including /health and OPTIONS, so a caller cannot tell "not
        // ready" apart from "unauthenticated" -- and skips the API-key check below, since a
        // loading-status response carries nothing worth protecting.
        ApiError error;
        error.status  = 503;
        error.type    = "service_unavailable";
        error.code    = "model_loading";
        error.message = "The model is still loading. Retry shortly.";
        // Weight load plus warmup measured ~10s on the 27B and longer on the 35B. Two seconds
        // is a polite poll interval rather than a promise about when readiness arrives.
        error.retry_after_seconds = 2;
        if (is_anthropic_path(req.path)) {
            write_anthropic_error(res, error, new_anthropic_request_id());
        } else {
            write_openai_error(res, error);
        }
        return httplib::Server::HandlerResponse::Handled;
    }
    if (!requires_api_key(options_.api_key, webui_enabled(), req)) {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    // Accept both the OpenAI-style bearer token and the Anthropic-style
    // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
    // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
    const bool bearer_ok =
        matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key);
    const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
    if (!bearer_ok && !x_api_key_ok) {
        ApiError error;
        error.status  = 401;
        error.type    = "invalid_request_error";
        error.code    = "invalid_api_key";
        error.message = "missing or invalid API key";
        // Render the 401 in the shape the target endpoint speaks.
        if (is_anthropic_path(req.path)) {
            write_anthropic_error(res, error, new_anthropic_request_id());
        } else {
            write_openai_error(res, error);
        }
        return httplib::Server::HandlerResponse::Handled;
    }
    return httplib::Server::HandlerResponse::Unhandled;
}

void HttpServer::register_post(const std::string& pattern, httplib::Server::Handler handler) {
    server_.Post(pattern, [handler = std::move(handler)](const httplib::Request& request,
                                                         httplib::Response& response,
                                                         const httplib::ContentReader& reader) {
        buffer_request_body(request, response, reader, handler);
    });
}

void HttpServer::register_delete(const std::string& pattern, httplib::Server::Handler handler) {
    server_.Delete(pattern, [handler = std::move(handler)](const httplib::Request& request,
                                                           httplib::Response& response,
                                                           const httplib::ContentReader& reader) {
        buffer_request_body(request, response, reader, handler);
    });
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers",
              "x-request-id, request-id, Retry-After, X-NInfer-LoRA"},
             {"Access-Control-Allow-Headers", std::string(kCorsAllowedHeaders)},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key. Headers a
        // client asks for beyond the fixed list (a WebUI's x-conversation-id, say) are allowed
        // too, since the preflight only gates which headers the browser may send.
        server_.Options(R"(.*)", [](const httplib::Request& req, httplib::Response& res) {
            res.status            = 204;
            const auto& requested = req.get_header_value("Access-Control-Request-Headers");
            if (!requested.empty()) {
                res.headers.erase("Access-Control-Allow-Headers");
                res.set_header("Access-Control-Allow-Headers",
                               std::string(kCorsAllowedHeaders) + ", " + requested);
            }
        });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        return pre_route(req, res);
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_openai_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    operational_log_.http_failure(
                        endpoint_name(req.path),
                        make_request_failure(RequestFailurePhase::Http, e.error()),
                        response_request_id(res));
                }
                if (is_anthropic_path(req.path)) {
                    write_anthropic_error(res, e.error(), new_anthropic_request_id());
                } else {
                    write_openai_error(res, e.error());
                }
            } catch (const std::exception& e) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, e.what()),
                    response_request_id(res));
                if (is_anthropic_path(req.path)) {
                    ApiError error;
                    error.status  = 500;
                    error.message = e.what();
                    write_anthropic_error(res, error, new_anthropic_request_id());
                } else {
                    write_exception(res, e);
                }
            } catch (...) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, "unknown error"),
                    response_request_id(res));
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                if (is_anthropic_path(req.path)) {
                    write_anthropic_error(res, error, new_anthropic_request_id());
                } else {
                    write_openai_error(res, error);
                }
            }
        });

    server_.Get("/health",
                [this](const httplib::Request&, httplib::Response& res) { handle_health(res); });
    server_.Get("/healthz", [this](const httplib::Request&, httplib::Response& res) {
        handle_atlas_healthz(res);
    });
    server_.Get("/readyz", [this](const httplib::Request&, httplib::Response& res) {
        handle_atlas_readyz(res);
    });
    server_.Get(api_route_pattern("/status"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_atlas_status(req, res);
                });
    register_post(api_route_pattern("/tokenize"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_atlas_v1_tokenize(req, res);
                  });
    register_post(api_route_pattern("/cache/warmup"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_atlas_cache_warmup(req, res);
                  });
    register_post(api_route_pattern(R"(/requests/([^/]+)/cancel)"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_atlas_request_cancel(req, res);
                  });
    server_.Get(api_route_pattern("/load"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_load(req, res);
                });
    server_.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        handle_metrics(req, res);
    });
    server_.Get("/stats", [this](const httplib::Request& req, httplib::Response& res) {
        handle_stats(req, res);
    });
    server_.Get(api_route_pattern("/stats"),
                [this](const httplib::Request&, httplib::Response& res) {
                    handle_decide_stats(res);
                });
    server_.Get("/slots", [this](const httplib::Request& req, httplib::Response& res) {
        handle_slots(req, res);
    });
    register_post(R"(/slots/(\d+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_slot_action(req, res);
    });
    register_post(api_route_pattern("/cache/clear"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_cache_clear(req, res);
                  });
    // The supervisor's graceful stop: POST /shutdown runs the Ctrl+Break path, gated by its own
    // --admin-token (not the API key). Registered only when a token is set, so the route is
    // absent -- and the port answers 404 -- otherwise.
    if (!options_.admin_token.empty()) {
        register_post("/shutdown", [this](const httplib::Request& req, httplib::Response& res) {
            handle_shutdown(req, res);
        });
    }
    server_.Get("/props", [this](const httplib::Request& req, httplib::Response& res) {
        handle_props(req, res);
    });
    server_.Get("/lora-adapters", [this](const httplib::Request& req, httplib::Response& res) {
        handle_lora_adapters(req, res);
    });
    for (const char* base : {"/v1", "/v1/"}) {
        server_.Get(base, [this](const httplib::Request&, httplib::Response& res) {
            res.set_content(
                make_api_index(public_model_id_.empty() ? std::string("router") : public_model_id_)
                    .dump(),
                kJsonType);
        });
    }
    server_.Get(api_route_pattern("/models"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_models(req, res);
                });
    // llama.cpp's router API, in single-model mode too: one model is still a catalog.
    server_.Get("/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_router_models(req, res);
    });
    server_.Get("/models/sse", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models_sse(req, res);
    });
    for (const char* action : {"load", "unload", "sleep"}) {
        register_post(std::string("/models/") + action,
                      [this, action](const httplib::Request& req, httplib::Response& res) {
                          handle_models_action(req, res, action);
                      });
    }
    // Before the single-model route below, which would take "<id>/residency" for a model id.
    server_.Get(api_route_pattern(R"(/models/(.+)/residency)"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_model_residency(req, res);
                });
    register_post(api_route_pattern(R"(/models/(.+)/suspend)"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_model_suspend(req, res);
                  });
    register_post(api_route_pattern(R"(/models/(.+)/resume)"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_model_resume(req, res);
                  });
    server_.Get(api_route_pattern(R"(/models/(.+))"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_model(req, res);
                });
    register_post(api_route_pattern("/chat/completions"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_chat_completions(req, res);
                  });
    register_post(api_route_pattern("/completions"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_text_completion(req, res, TextCompletionDialect::OpenAI);
                  });
    for (const char* path : {"/completion", "/completions"}) {
        register_post(path, [this](const httplib::Request& req, httplib::Response& res) {
            handle_text_completion(req, res, TextCompletionDialect::LlamaCpp);
        });
    }
    register_post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
        handle_tokenize(req, res);
    });
    register_post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) {
        handle_detokenize(req, res);
    });
    register_post("/apply-template", [this](const httplib::Request& req, httplib::Response& res) {
        handle_apply_template(req, res);
    });
    for (const char* endpoint : {"/rerank", "/reranking"}) {
        const auto rerank = [this](const httplib::Request& req, httplib::Response& res) {
            handle_rerank(req, res);
        };
        register_post(endpoint, rerank);
        register_post(api_route_pattern(endpoint), rerank);
    }
    const httplib::Server::Handler systemone = [this](const auto& req, auto& res) {
        handle_decisions(req, res, DecisionDialect::SystemOne);
    };
    server_.Post(api_route_pattern("/systemone"),
                 [this, systemone](const httplib::Request& req, httplib::Response& res,
                                   const httplib::ContentReader& reader) {
                     if (!read_coded_systemone_request(req, res, reader, options_.max_request_bytes,
                                                       systemone)) {
                         buffer_request_body(req, res, reader, systemone);
                     }
                 });
    register_post(api_route_pattern("/decisions"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_decisions(req, res, DecisionDialect::OpenAI);
                  });
    const httplib::Server::Handler decide = [this](const auto& req, auto& res) {
        handle_decide(req, res);
    };
    server_.Post(api_route_pattern("/decide"),
                 [this, decide](const httplib::Request& req, httplib::Response& res,
                                const httplib::ContentReader& reader) {
                     if (!read_coded_systemone_request(req, res, reader, options_.max_request_bytes,
                                                       decide)) {
                         buffer_request_body(req, res, reader, decide);
                     }
                 });
    register_post(api_route_pattern("/responses"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_responses(req, res);
                  });
    register_post(api_route_pattern("/responses/input_tokens"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_response_input_tokens(req, res);
                  });
    register_post(api_route_pattern("/responses/compact"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_response_compact(req, res);
                  });
    register_post(api_route_pattern("/answer_now"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_answer_now(req, res);
                  });
    register_post(api_route_pattern(R"(/responses/([^/]+)/cancel)"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_response_cancel(req, res);
                  });
    server_.Get(api_route_pattern(R"(/responses/([^/]+)/input_items)"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(api_route_pattern(R"(/responses/([^/]+))"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    register_delete(api_route_pattern(R"(/responses/([^/]+))"),
                    [this](const httplib::Request& req, httplib::Response& res) {
                        handle_response_delete(req, res);
                    });
    register_post(api_route_pattern("/messages/count_tokens"),
                  [this](const httplib::Request& req, httplib::Response& res) {
                      handle_count_tokens(req, res);
                  });
    register_post(
        api_route_pattern("/messages"),
        [this](const httplib::Request& req, httplib::Response& res) { handle_messages(req, res); });
    if (options_.webui_mcp_proxy) {
        const auto relay = [](const httplib::Request& req, httplib::Response& res) {
            relay_mcp_proxy(req, res);
        };
        server_.Get(kMcpProxyPath, relay);
        register_post(kMcpProxyPath, relay);
        register_delete(kMcpProxyPath, relay);
    }
    // Registered last: httplib tries routes in order, so every API route above wins its path.
    if (webui_enabled()) {
        server_.Get(R"(/.*)", [this](const httplib::Request& req, httplib::Response& res) {
            handle_webui(req, res);
        });
    }
}

bool HttpServer::webui_enabled() const noexcept {
    return options_.enable_webui && !webui_assets().empty();
}

void HttpServer::handle_webui(const httplib::Request& req, httplib::Response& res) const {
    if (is_api_path(req.path)) {
        res.status = 404;
        return;
    }
    const bool gzip         = req.get_header_value("Accept-Encoding").find("gzip") != std::string::npos;
    const WebUiAsset* asset = req.path.size() > 1
                                  ? find_webui_asset(std::string_view(req.path).substr(1), gzip)
                                  : nullptr;
    if (asset == nullptr) { asset = find_webui_asset("index.html", gzip); }
    if (asset == nullptr) {
        res.status = 404;
        return;
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_header("ETag", std::string(asset->etag));
    res.set_header("Vary", "Accept-Encoding");
    if (!asset->encoding.empty()) {
        res.set_header("Content-Encoding", std::string(asset->encoding));
    }
    if (req.get_header_value("If-None-Match") == asset->etag) {
        res.status = 304;
        return;
    }
    res.set_content(reinterpret_cast<const char*>(asset->bytes.data()), asset->bytes.size(),
                    std::string(asset->content_type));
}

// llama.cpp-shaped slot listing: one entry per private context-cache catalog cell. A cell an
// active request will publish into reports that request's prompt and reused tokens; a retained
// cell reports the session depth as both, with its session digest and restorable checkpoints.
void HttpServer::handle_slots(const httplib::Request& req, httplib::Response& res) const {
    ModelRegistry::Lease lease;
    try {
        lease = lease_query_model(req);
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }
    GenerationService& service = lease.service();
    // The Engine's resolved backend: without --spec it may draft (SpeculativeOptions::automatic).
    const bool speculative =
        service.engine_options().speculative.backend != ninfer::SpeculativeBackend::None;
    const std::uint32_t context                 = service.options().max_context;
    const std::vector<ninfer::SlotState> states = service.slot_states();
    nlohmann::json slots                        = nlohmann::json::array();
    for (std::size_t index = 0; index < states.size(); ++index) {
        const ninfer::SlotState& state = states[index];
        nlohmann::json checkpoints     = nlohmann::json::array();
        for (const ninfer::SlotCheckpoint& checkpoint : state.checkpoints) {
            checkpoints.push_back({{"frontier", checkpoint.frontier},
                                   {"session_digest", checkpoint.session_digest}});
        }
        slots.push_back({{"id", index},
                         {"is_processing", state.processing},
                         {"retained", state.retained},
                         {"session_digest", state.session_digest},
                         {"checkpoints", std::move(checkpoints)},
                         {"n_ctx", context},
                         {"n_prompt_tokens", state.prompt_tokens},
                         {"n_prompt_tokens_cache", state.cached_tokens},
                         {"speculative", speculative}});
    }
    res.set_header("Cache-Control", "no-store");
    res.set_content(slots.dump(), kJsonType);
}

// POST /v1/cache/clear: the model forgets every earlier prompt. The body is empty or {}; ?model=
// names one of several models.
void HttpServer::handle_cache_clear(const httplib::Request& req, httplib::Response& res) {
    const auto fail = [&res](int status, std::string code, std::string message) {
        ApiError error;
        error.status  = status;
        error.type    = status >= 500 ? "server_error" : "invalid_request_error";
        error.code    = std::move(code);
        error.message = std::move(message);
        write_openai_error(res, error);
    };
    if (!req.body.empty()) {
        const nlohmann::json body = nlohmann::json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.empty()) {
            fail(400, "invalid_request", "request body must be empty or {}");
            return;
        }
    }
    try {
        ModelRegistry::Lease lease = lease_query_model(req);
        lease.service().clear_cache();
        registry_->forget_conversations(lease);
        operational_log_.cache_cleared(lease.instance());
        res.set_content(nlohmann::json{{"model", lease.instance()}, {"cleared", true}}.dump(),
                        kJsonType);
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
    } catch (const ninfer::RequestError& error) {
        if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
            fail(409, "cache_busy", error.what());
        } else {
            fail(503, "service_unavailable", error.what());
        }
    } catch (const std::invalid_argument& refused) {
        fail(400, "cache_clear_failed", refused.what());
    }
}

// llama.cpp-shaped session persistence: POST /slots/{id}?action=save|restore|erase with
// {"filename": NAME} for save and restore and an optional {"if_digest": DIGEST} precondition on
// save and erase. Enabled only by --slot-save-path; names are confined to that directory.
void HttpServer::handle_slot_action(const httplib::Request& req, httplib::Response& res) {
    const auto fail = [&res](int status, std::string code, std::string message) {
        ApiError error;
        error.status  = status;
        error.type    = status >= 500 ? "server_error" : "invalid_request_error";
        error.code    = std::move(code);
        error.message = std::move(message);
        write_openai_error(res, error);
    };
    if (options_.slot_save_path.empty()) {
        fail(501, "slot_persistence_disabled",
             "this server was started without --slot-save-path; slot save/restore is disabled");
        return;
    }
    ModelRegistry::Lease lease;
    try {
        lease = lease_query_model(req);
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }
    GenerationService& service = lease.service();
    const std::string id_text = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(id_text);
    } catch (const std::exception&) {
        fail(400, "invalid_slot", "slot id is not a number");
        return;
    }
    // Range-checked before narrowing, so an id past 2^32 is refused rather than wrapped.
    const std::size_t slot_count = service.slot_states().size();
    if (parsed >= slot_count) {
        fail(400, "invalid_slot",
             "slot " + id_text + " is outside this server's " + std::to_string(slot_count) +
                 " slots");
        return;
    }
    const auto slot = static_cast<std::uint32_t>(parsed);
    const std::string action = req.get_param_value("action");

    std::string filename;
    std::string if_digest;
    try {
        const nlohmann::json body =
            req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
        if (!body.is_object()) { throw std::invalid_argument("body is not an object"); }
        filename  = body.value("filename", std::string());
        if_digest = body.value("if_digest", std::string());
    } catch (const std::exception&) {
        fail(400, "invalid_request",
             "request body must be a JSON object with string filename and if_digest");
        return;
    }

    try {
        if (action == "erase") {
            const std::uint32_t erased = service.slot_erase(slot, if_digest);
            operational_log_.slot_erased(slot, erased);
            res.set_content(nlohmann::json{{"id_slot", slot}, {"n_erased", erased}}.dump(),
                            kJsonType);
            return;
        }
        if (action != "save" && action != "restore") {
            fail(400, "invalid_action", "action must be save, restore, or erase");
            return;
        }
        const std::optional<std::string> sanitized = sanitize_slot_filename(filename);
        if (!sanitized) {
            fail(400, "invalid_filename",
                 "filename must be 1-" + std::to_string(kSlotFilenameMaxBytes) +
                     " characters of [A-Za-z0-9._-], must not start or end with a dot, and "
                     "must not name a device");
            return;
        }
        const std::string path = (options_.slot_save_path / *sanitized).string();
        if (action == "save") {
            const ninfer::SlotSaveResult saved = service.slot_save(slot, path, if_digest);
            operational_log_.slot_saved(slot, *sanitized, saved);
            res.set_content(nlohmann::json{{"id_slot", slot},
                                           {"filename", *sanitized},
                                           {"n_saved", saved.tokens},
                                           {"n_written", saved.bytes},
                                           {"session_digest", saved.session_digest},
                                           {"timings", {{"save_ms", saved.seconds * 1000.0}}}}
                                .dump(),
                            kJsonType);
        } else {
            const ninfer::SlotRestoreResult restored = service.slot_restore(slot, path);
            operational_log_.slot_restored(slot, *sanitized, restored);
            res.set_content(nlohmann::json{{"id_slot", slot},
                                           {"filename", *sanitized},
                                           {"n_restored", restored.tokens},
                                           {"n_read", restored.bytes},
                                           {"session_digest", restored.session_digest},
                                           {"timings", {{"restore_ms", restored.seconds * 1000.0}}}}
                                .dump(),
                            kJsonType);
        }
    } catch (const ninfer::RequestError& error) {
        if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
            fail(409, "slot_busy", error.what());
        } else {
            fail(503, "service_unavailable", error.what());
        }
    } catch (const ninfer::SlotSessionMismatch& mismatch) {
        fail(409, "slot_session_mismatch", mismatch.what());
    } catch (const std::invalid_argument& rejected) {
        fail(400, "slot_" + action + "_failed", rejected.what());
    } catch (const std::bad_alloc& short_of_memory) {
        fail(503, "service_unavailable", short_of_memory.what());
    }
}

LoadSample HttpServer::load_sample(GenerationService& service) const {
    LoadSample sample;
    sample.uptime_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - attached_at_).count();
    sample.admitted_requests      = service.admitted_requests();
    sample.peak_admitted_requests = service.peak_admitted_requests();
    sample.stats                  = service.runtime_stats();
    return sample;
}

void HttpServer::handle_load(const httplib::Request& req, httplib::Response& res) const {
    try {
        const ModelRegistry::Lease lease = lease_query_model(req);
        res.set_header("Cache-Control", "no-store");
        res.set_content(make_load_report(model_facts(lease).capacity, load_sample(lease.service())),
                        kJsonType);
    } catch (const ApiException& exception) { write_openai_error(res, exception.error()); }
}

void HttpServer::handle_stats(const httplib::Request& req, httplib::Response& res) const {
    try {
        const ModelRegistry::Lease lease = lease_query_model(req);
        res.set_header("Cache-Control", "no-store");
        res.set_content(
            make_stats_report(model_facts(lease).capacity, load_sample(lease.service())),
            kJsonType);
    } catch (const ApiException& exception) { write_openai_error(res, exception.error()); }
}

// The pollers' own listener: one worker and no generation routes, so a dashboard or watchdog is
// never queued behind the connections the request pool is serving. It applies the same readiness
// and API-key rules as the main listener.
void HttpServer::register_stats_routes() {
    stats_server_.new_task_queue = [] { return new httplib::ThreadPool(1, 1, 64); };
    stats_server_.new_task_queue = [] { return new httplib::ThreadPool(4, 8, 8); };
    stats_server_.set_socket_options(configure_http_server_socket);
    stats_server_.set_pre_routing_handler(
        [this](const httplib::Request& req, httplib::Response& res) {
            return pre_route(req, res);
        });
    stats_server_.Get(
        "/health", [this](const httplib::Request&, httplib::Response& res) { handle_health(res); });
    stats_server_.Get("/healthz", [this](const httplib::Request&, httplib::Response& res) {
        handle_atlas_healthz(res);
    });
    stats_server_.Get("/readyz", [this](const httplib::Request&, httplib::Response& res) {
        handle_atlas_readyz(res);
    });
    stats_server_.Post("/admin/cache/evict",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_admin_cache_evict(req, res);
                       });
    stats_server_.Post("/admin/model/sleep",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_admin_model_sleep(req, res);
                       });
    stats_server_.Post("/admin/model/unload",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_admin_model_unload(req, res);
                       });
    stats_server_.Post("/admin/model/wake",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_admin_model_wake(req, res);
                       });
    stats_server_.Get("/stats", [this](const httplib::Request& req, httplib::Response& res) {
        handle_stats(req, res);
    });
    stats_server_.Get("/v1/load", [this](const httplib::Request& req, httplib::Response& res) {
        handle_load(req, res);
    });
    stats_server_.Get("/v1/status", [this](const httplib::Request& req, httplib::Response& res) {
        handle_atlas_status(req, res);
    });
    stats_server_.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        handle_metrics(req, res);
    });
    stats_server_.Post("/admin/metrics/reset",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_metrics_reset(req, res);
                       });
    stats_server_.Get("/admin/runtime-knobs",
                      [this](const httplib::Request&, httplib::Response& res) {
                          handle_atlas_runtime_knobs_get(res);
                      });
    stats_server_.Patch("/admin/runtime-knobs",
                        [this](const httplib::Request& req, httplib::Response& res) {
                            handle_atlas_runtime_knobs_patch(req, res);
                        });
    stats_server_.Post("/admin/runtime-knobs/reset",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_runtime_knobs_reset(req, res);
                       });
    stats_server_.Get("/v1/rsi/workload-profile",
                      [this](const httplib::Request&, httplib::Response& res) {
                          handle_atlas_workload_profile_get(res);
                      });
    stats_server_.Post("/v1/rsi/workload-profile/reset",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_workload_profile_reset(req, res);
                       });
    stats_server_.Get("/v1/rsi/preempt-watch",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          handle_atlas_rsi_preempt_watch(req, res);
                      });
    stats_server_.Get("/v1/rsi/status",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/false);
                      });
    stats_server_.Get("/v1/rsi/policy",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/false);
                      });
    stats_server_.Put("/v1/rsi/policy",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                      });
    stats_server_.Get("/v1/rsi/proposals",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/false);
                      });
    stats_server_.Get(R"(/v1/rsi/proposals/([^/]+))",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/false);
                      });
    stats_server_.Post(R"(/v1/rsi/proposals/([^/]+)/approve)",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                       });
    stats_server_.Post(R"(/v1/rsi/proposals/([^/]+)/reject)",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                       });
    stats_server_.Post(R"(/v1/rsi/proposals/([^/]+)/rollback)",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                       });
    stats_server_.Post("/v1/rsi/trigger",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                       });
    stats_server_.Post("/v1/rsi/calibrate-nvme",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                       });
    stats_server_.Post("/v1/rsi/reconcile",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/true);
                       });
    stats_server_.Get("/v1/rsi/ledger",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          proxy_atlas_rsi_control(req, res, /*require_admin_auth=*/false);
                      });
    stats_server_.Get("/debug/config",
                      [this](const httplib::Request&, httplib::Response& res) {
                          handle_atlas_debug_config(res);
                      });
    stats_server_.Get("/debug/memory",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          handle_atlas_debug_memory(req, res);
                      });
    stats_server_.Get("/debug/slots",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          handle_atlas_debug_slots(req, res);
                      });
    stats_server_.Get("/debug/cache",
                      [this](const httplib::Request& req, httplib::Response& res) {
                          handle_atlas_debug_cache(req, res);
                      });
    stats_server_.Post("/debug/profile",
                       [this](const httplib::Request& req, httplib::Response& res) {
                           handle_atlas_debug_profile(req, res);
                       });
}

void HttpServer::handle_health(httplib::Response& res) const {
    // A router is healthy while it runs: its models load on demand. One model is healthy while its
    // Engine serves, which includes a model that sleeps but wakes for the next request.
    bool available = registry_ != nullptr;
    if (available && !registry_->router()) {
        // Of a model's copies (--copies), one that serves is enough.
        available = false;
        for (const ModelStatusSnapshot& status : registry_->status()) {
            if (status.held) { continue; }
            if (status.state == ModelState::Sleeping) { available = true; }
            if (status.state != ModelState::Loaded) { continue; }
            if (auto lease = registry_->observe(status.id)) {
                available = available || lease->service().is_available();
            }
        }
    }
    res.status           = available ? 200 : 503;
    res.set_content(nlohmann::json{{"status", available ? "ok" : "unavailable"},
                                   {"version", options_.build_version}}
                        .dump(),
                    kJsonType);
}

bool HttpServer::authorize_admin_write(const httplib::Request& req,
                                       httplib::Response& res) const {
    if (options_.admin_token.empty()) { return true; }
    const bool bearer_ok =
        matches_bearer_credential(req.get_header_value("Authorization"), options_.admin_token);
    const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.admin_token;
    const bool x_admin_ok = req.get_header_value("X-Atlas-Admin-Token") == options_.admin_token;
    if (bearer_ok || x_api_key_ok || x_admin_ok) { return true; }
    ApiError error;
    error.status  = 401;
    error.type    = "invalid_request_error";
    error.code    = "invalid_api_key";
    error.message = "missing or invalid admin token";
    write_openai_error(res, error);
    return false;
}

bool HttpServer::is_authorized_rsi_probe(const httplib::Request& req) const {
    if (req.get_header_value("X-Atlas-Rsi-Probe") != "1") { return false; }
    if (options_.admin_token.empty()) { return true; }
    return matches_bearer_credential(req.get_header_value("Authorization"), options_.admin_token) ||
           req.get_header_value("x-api-key") == options_.admin_token ||
           req.get_header_value("X-Atlas-Admin-Token") == options_.admin_token;
}

void HttpServer::notify_foreground_arrival_if_needed(bool is_rsi_probe) {
    if (!is_rsi_probe) { foreground_preempt_.notify(); }
}

std::string HttpServer::effective_rsi_control_endpoint() const {
    if (!options_.rsi_control_endpoint.empty()) { return options_.rsi_control_endpoint; }
    if (!options_.context_cache.disk_kv_path.empty()) {
        std::filesystem::path p(options_.context_cache.disk_kv_path);
        const auto parent = p.parent_path();
        if (!parent.empty()) {
            return "unix://" + (parent / "rsi" / "control.sock").string();
        }
    }
    return "unix:///cache/rsi/control.sock";
}

void HttpServer::handle_shutdown(const httplib::Request& req, httplib::Response& res) {
    // The route exists only when --admin-token is set. When an engine API key is configured,
    // pre_route has already required it on this request, so a caller then carries two keys: the
    // engine key as the bearer and this token as x-api-key. Accept the token in either header;
    // without an engine key the caller simply presents the token as the bearer.
    if (!authorize_admin_write(req, res)) { return; }
    // Acknowledge, then stop off this thread: the stop closes the listener and tears the server
    // down, and main() can then exit the process before this connection's response is flushed. A
    // detached thread that fires the stop shortly after we return guarantees the 202 reaches the
    // caller; the stop itself (cancel requests, save the prefix cache) outlives it either way.
    res.status         = 202;
    res.set_content(R"({"status":"stopping","message":"graceful stop requested; the server "
                         "exits after cancelling requests and saving its prefix cache"})",
                    kJsonType);
    std::function<void()> handler = shutdown_handler_;
    if (handler) {
        std::thread([handler = std::move(handler)] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            handler();
        }).detach();
    }
}

void HttpServer::handle_metrics(const httplib::Request& req, httplib::Response& res) const {
    try {
        const ModelRegistry::Lease lease = lease_query_model(req);
        res.set_header("Cache-Control", "no-store");
        const std::vector<ninfer::GpuReading> gpus = ninfer::read_gpu_telemetry();
        const LoadCapacity cap                     = model_facts(lease).capacity;
        const LoadSample sample                    = load_sample(lease.service());
        std::string body                           = metrics_.render(cap, sample, gpus);
        std::optional<ModelState> st;
        if (registry_ != nullptr) {
            if (const auto snap = registry_->status(lease.model())) { st = snap->state; }
        }
        append_atlas_prometheus_metrics(body, st, &cap, &sample, gpus);
        res.set_content(std::move(body), "text/plain; version=0.0.4; charset=utf-8");
    } catch (const ApiException& exception) { write_openai_error(res, exception.error()); }
}

void HttpServer::handle_atlas_status(const httplib::Request&, httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    std::optional<ModelState> st;
    std::optional<LoadCapacity> cap;
    std::optional<LoadSample> sample;
    if (registry_ != nullptr && !public_model_id_.empty()) {
        if (const auto snap = registry_->status(public_model_id_)) { st = snap->state; }
        if (auto lease = registry_->observe(public_model_id_)) {
            cap    = model_facts(*lease).capacity;
            sample = load_sample(lease->service());
        }
    }
    const std::vector<ninfer::GpuReading> gpus = ninfer::read_gpu_telemetry();
    const std::uint32_t fg_active = foreground_active_requests_.load(std::memory_order_relaxed);
    const std::uint64_t fg_seq    = foreground_preempt_.seq();
    const auto json = build_atlas_status_json(
        options_, public_model_id_, st, cap ? &*cap : nullptr, sample ? &*sample : nullptr, gpus,
        fg_active, fg_seq);
    res.status = 200;
    res.set_content(json.dump(), "application/json");
}

void HttpServer::handle_atlas_debug_config(httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    res.status = 200;
    res.set_content(build_atlas_debug_config_json(options_, public_model_id_).dump(),
                    "application/json");
}

void HttpServer::handle_atlas_debug_memory(const httplib::Request&, httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    std::optional<LoadCapacity> cap;
    if (registry_ != nullptr && !public_model_id_.empty()) {
        if (auto lease = registry_->observe(public_model_id_)) {
            cap = model_facts(*lease).capacity;
        }
    }
    const std::vector<ninfer::GpuReading> gpus = ninfer::read_gpu_telemetry();
    res.status = 200;
    res.set_content(build_atlas_debug_memory_json(cap ? &*cap : nullptr, gpus).dump(),
                    "application/json");
}

void HttpServer::handle_atlas_debug_slots(const httplib::Request&, httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    std::optional<LoadCapacity> cap;
    std::optional<LoadSample> sample;
    if (registry_ != nullptr && !public_model_id_.empty()) {
        if (auto lease = registry_->observe(public_model_id_)) {
            cap    = model_facts(*lease).capacity;
            sample = load_sample(lease->service());
        }
    }
    res.status = 200;
    res.set_content(
        build_atlas_debug_slots_json(options_, cap ? &*cap : nullptr, sample ? &*sample : nullptr)
            .dump(),
        "application/json");
}

void HttpServer::handle_atlas_debug_cache(const httplib::Request&, httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    std::optional<LoadCapacity> cap;
    std::optional<LoadSample> sample;
    if (registry_ != nullptr && !public_model_id_.empty()) {
        if (auto lease = registry_->observe(public_model_id_)) {
            cap    = model_facts(*lease).capacity;
            sample = load_sample(lease->service());
        }
    }
    res.status = 200;
    res.set_content(
        build_atlas_debug_cache_json(cap ? &*cap : nullptr, sample ? &*sample : nullptr).dump(),
        "application/json");
}

void HttpServer::handle_atlas_debug_profile(const httplib::Request&, httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    if (!options_.enable_debug_endpoints) {
        res.status = 403;
        res.set_content(
            R"({"error":{"type":"permission_error","code":"debug_endpoints_disabled","message":"POST /debug/profile requires --enable-debug-endpoints=on"}})",
            "application/json");
        return;
    }
    std::optional<LoadCapacity> cap;
    std::optional<LoadSample> sample;
    if (registry_ != nullptr && !public_model_id_.empty()) {
        if (auto lease = registry_->observe(public_model_id_)) {
            cap    = model_facts(*lease).capacity;
            sample = load_sample(lease->service());
        }
    }
    const std::vector<ninfer::GpuReading> gpus = ninfer::read_gpu_telemetry();
    res.status = 200;
    res.set_content(build_atlas_debug_profile_json(cap ? &*cap : nullptr,
                                                   sample ? &*sample : nullptr, gpus)
                        .dump(),
                    "application/json");
}

void HttpServer::handle_atlas_metrics_reset(const httplib::Request& req,
                                            httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    if (!authorize_admin_write(req, res)) { return; }
    const std::uint64_t wid = reset_atlas_metrics_window();
    res.status              = 200;
    res.set_content(nlohmann::json{{"ok", true}, {"window_id", wid}}.dump(), "application/json");
}

void HttpServer::handle_atlas_runtime_knobs_get(httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    res.status = 200;
    res.set_content(build_atlas_runtime_knobs_json(options_, public_model_id_).dump(),
                    "application/json");
}

void HttpServer::handle_atlas_runtime_knobs_patch(const httplib::Request& req,
                                                  httplib::Response& res) {
    res.set_header("Cache-Control", "no-store");
    if (!authorize_admin_write(req, res)) { return; }
    nlohmann::json body;
    try {
        body = req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        res.status = 400;
        res.set_content(
            R"({"ok":false,"error":"request body is not valid JSON"})",
            "application/json");
        return;
    }
    const auto result = apply_atlas_runtime_knobs_patch_json(body);
    if (!result.ok) {
        res.status = 400;
        res.set_content(
            nlohmann::json{{"ok", false}, {"generation", result.generation}, {"error", result.error}}
                .dump(),
            "application/json");
        return;
    }
    nlohmann::json payload = build_atlas_runtime_knobs_json(options_, public_model_id_);
    payload["ok"]          = true;
    payload["applied"]     = result.applied_keys;
    res.status             = 200;
    res.set_content(payload.dump(), "application/json");
}

void HttpServer::handle_atlas_runtime_knobs_reset(const httplib::Request& req,
                                                  httplib::Response& res) {
    res.set_header("Cache-Control", "no-store");
    if (!authorize_admin_write(req, res)) { return; }
    (void)ninfer::reset_runtime_knobs_to_baseline();
    nlohmann::json payload = build_atlas_runtime_knobs_json(options_, public_model_id_);
    payload["ok"]          = true;
    payload["reset"]       = true;
    res.status             = 200;
    res.set_content(payload.dump(), "application/json");
}

void HttpServer::handle_atlas_workload_profile_get(httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    std::optional<ModelState> st;
    std::uint32_t active = active_http_requests_.load(std::memory_order_relaxed);
    if (registry_ != nullptr && !public_model_id_.empty()) {
        if (const auto snap = registry_->status(public_model_id_)) { st = snap->state; }
        if (auto lease = registry_->observe(public_model_id_)) {
            const auto sample = load_sample(lease->service());
            active            = std::max(active, sample.stats.running_requests);
        }
    }
    const std::uint32_t fg_active = foreground_active_requests_.load(std::memory_order_relaxed);
    const std::uint64_t fg_seq    = foreground_preempt_.seq();
    res.status = 200;
    res.set_content(
        build_atlas_workload_profile_json(options_, public_model_id_, st, active, fg_active, fg_seq)
            .dump(),
        "application/json");
}

void HttpServer::handle_atlas_workload_profile_reset(const httplib::Request& req,
                                                     httplib::Response& res) {
    res.set_header("Cache-Control", "no-store");
    if (!authorize_admin_write(req, res)) { return; }
    ninfer::reset_workload_fingerprint();
    res.status = 200;
    res.set_content(nlohmann::json{{"ok", true}, {"reset", true}}.dump(), "application/json");
}

void HttpServer::handle_atlas_rsi_preempt_watch(const httplib::Request& req,
                                                httplib::Response& res) {
    res.set_header("Cache-Control", "no-store");
    std::uint64_t since_seq = foreground_preempt_.seq();
    if (req.has_param("since_seq")) {
        try {
            since_seq = std::stoull(req.get_param_value("since_seq"));
        } catch (const std::exception&) {
            res.status = 400;
            res.set_content(R"({"ok":false,"error":"since_seq must be an unsigned integer"})",
                            "application/json");
            return;
        }
    }
    std::uint32_t timeout_ms = 5000U;
    if (req.has_param("timeout_ms")) {
        try {
            const auto raw = std::stoull(req.get_param_value("timeout_ms"));
            timeout_ms = static_cast<std::uint32_t>(std::clamp<unsigned long long>(raw, 10ULL, 15000ULL));
        } catch (const std::exception&) {
            res.status = 400;
            res.set_content(R"({"ok":false,"error":"timeout_ms must be an unsigned integer"})",
                            "application/json");
            return;
        }
    }
    std::uint64_t observed_seq = foreground_preempt_.seq();
    const bool already_active  = foreground_active_requests_.load(std::memory_order_acquire) > 0U;
    const bool preempted       =
        already_active || foreground_preempt_.wait_after(since_seq, timeout_ms, &observed_seq);
    const std::uint32_t fg_active = foreground_active_requests_.load(std::memory_order_relaxed);
    res.status = 200;
    res.set_content(nlohmann::json{
                        {"preempted", preempted},
                        {"foreground_request_seq", observed_seq},
                        {"foreground_active_requests", fg_active},
                        {"idle_seconds", ninfer::current_workload_idle_seconds(fg_active)},
                    }
                        .dump(),
                    "application/json");
}

void HttpServer::proxy_atlas_rsi_control(const httplib::Request& req, httplib::Response& res,
                                         bool require_admin_auth) {
    res.set_header("Cache-Control", "no-store");
    if (require_admin_auth && !authorize_admin_write(req, res)) { return; }

    const std::string endpoint = effective_rsi_control_endpoint();
    const std::string target   = req.target.empty() ? req.path : req.target;
    const auto respond_detached = [&]() {
        const std::uint32_t fg_active =
            foreground_active_requests_.load(std::memory_order_relaxed);
        if (req.method == "GET" && req.path == "/v1/rsi/status") {
            res.status = 200;
            res.set_content(
                nlohmann::json{
                    {"schema_version", 1},
                    {"attached", false},
                    {"state", "DETACHED"},
                    {"control_endpoint", endpoint},
                    {"model_id", public_model_id_},
                    {"foreground_active_requests", fg_active},
                    {"foreground_request_seq", foreground_preempt_.seq()},
                    {"idle_seconds", ninfer::current_workload_idle_seconds(fg_active)},
                    {"message", "RSI sidecar daemon not running; launch scripts/atlasinfer-rsi daemon"},
                }
                    .dump(),
                "application/json");
            return;
        }
        res.status = 503;
        res.set_content(
            nlohmann::json{
                {"error",
                 {{"type", "server_error"},
                  {"code", "rsi_daemon_unavailable"},
                  {"message", "RSI orchestrator daemon is not reachable at " + endpoint}}}}
                .dump(),
            "application/json");
    };

    try {
        std::unique_ptr<httplib::Client> client;
        if (endpoint.starts_with("unix://")) {
#ifndef _WIN32
            const std::string sock_path = endpoint.substr(std::string_view("unix://").size());
            if (sock_path.empty() || !std::filesystem::exists(sock_path)) {
                respond_detached();
                return;
            }
            client = std::make_unique<httplib::Client>(sock_path);
            client->set_address_family(AF_UNIX);
#else
            respond_detached();
            return;
#endif
        } else if (endpoint.starts_with("http://")) {
            client = std::make_unique<httplib::Client>(endpoint);
        } else {
            respond_detached();
            return;
        }
        client->set_connection_timeout(2, 0);
        const bool long_op = (req.path == "/v1/rsi/trigger" || req.path == "/v1/rsi/calibrate-nvme");
        client->set_read_timeout(long_op ? 300 : 30, 0);
        client->set_write_timeout(15, 0);

        httplib::Headers fwd_headers;
        if (const auto auth = req.get_header_value("Authorization"); !auth.empty()) {
            fwd_headers.emplace("Authorization", auth);
        }
        if (const auto key = req.get_header_value("x-api-key"); !key.empty()) {
            fwd_headers.emplace("x-api-key", key);
        }
        if (const auto adm = req.get_header_value("X-Atlas-Admin-Token"); !adm.empty()) {
            fwd_headers.emplace("X-Atlas-Admin-Token", adm);
        }

        httplib::Result result;
        if (req.method == "GET") {
            result = client->Get(target, fwd_headers);
        } else if (req.method == "POST") {
            result = client->Post(target, fwd_headers, req.body, "application/json");
        } else if (req.method == "PUT") {
            result = client->Put(target, fwd_headers, req.body, "application/json");
        } else {
            res.status = 405;
            res.set_content(R"({"error":{"code":"method_not_allowed"}})", "application/json");
            return;
        }
        if (!result) {
            respond_detached();
            return;
        }
        res.status = result->status;
        res.set_content(result->body,
                        result->get_header_value("Content-Type").empty()
                            ? "application/json"
                            : result->get_header_value("Content-Type"));
    } catch (const std::exception&) {
        respond_detached();
    }
}

void HttpServer::handle_atlas_healthz(httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    res.status = 200;
    res.set_content(nlohmann::json{{"status", "ok"}, {"version", options_.build_version}}.dump(),
                    "application/json");
}

void HttpServer::handle_atlas_readyz(httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    std::optional<ModelState> st;
    bool is_ready = ready_.load(std::memory_order_acquire) && registry_ != nullptr;
    if (is_ready && !public_model_id_.empty()) {
        if (const auto snap = registry_->status(public_model_id_)) {
            st       = snap->state;
            is_ready = (!snap->held && snap->state == ModelState::Loaded);
        } else {
            is_ready = false;
        }
    }
    res.status = is_ready ? 200 : 503;
    res.set_content(nlohmann::json{{"status", is_ready ? "ready" : "not_ready"},
                                   {"state", atlas_residency_state_name(st)}}
                        .dump(),
                    "application/json");
}

void HttpServer::handle_atlas_v1_tokenize(const httplib::Request& req, httplib::Response& res) const {
    try {
        nlohmann::json body = nlohmann::json::parse(req.body);
        if (!body.is_object()) {
            throw std::invalid_argument("request body must be a JSON object");
        }
        std::string model = body.contains("model") && body["model"].is_string()
                                ? body["model"].get<std::string>()
                                : public_model_id_;
        // Observe without waking a sleeping GPU (supports L1-asleep CPU tokenization).
        std::optional<ModelRegistry::Lease> lease;
        if (registry_ != nullptr && !model.empty()) { lease = registry_->observe(model); }
        if (!lease) { lease = lease_model(model, req); }
        const GenerationService& service = lease->service();

        const bool render_template =
            body.value("render_chat_template", body.contains("messages"));
        std::string text;
        if (render_template && body.contains("messages")) {
            if (!body.contains("model") || !body["model"].is_string()) { body["model"] = model; }
            const OpenAIChatRequest chat_req =
                parse_chat_completion_request(body, request_limits(options_));
            text = service.render_prompt(chat_req.generation,
                                         [&req] { return client_disconnected(req); });
        } else if (body.contains("content") && body["content"].is_string()) {
            text = body["content"].get<std::string>();
        } else if (body.contains("text") && body["text"].is_string()) {
            text = body["text"].get<std::string>();
        } else {
            throw std::invalid_argument("provide either messages or content/text");
        }
        const bool parse_special = body.value("parse_special", true);
        const std::vector<ninfer::TokenId> ids = service.tokenize(text, parse_special);
        nlohmann::json tok_arr = nlohmann::json::array();
        for (const auto id : ids) { tok_arr.push_back(id); }
        res.status = 200;
        res.set_content(nlohmann::json{{"token_count", ids.size()},
                                       {"tokens", std::move(tok_arr)},
                                       {"rendered_template", render_template}}
                            .dump(),
                        "application/json");
    } catch (const ApiException& ex) {
        write_openai_error(res, ex.error());
    } catch (const std::exception& ex) {
        ApiError err;
        err.status  = 400;
        err.type    = "invalid_request_error";
        err.message = ex.what();
        write_openai_error(res, err);
    }
}

void HttpServer::handle_atlas_cache_warmup(const httplib::Request& req, httplib::Response& res) {
    try {
        nlohmann::json body = nlohmann::json::parse(req.body);
        if (!body.is_object()) {
            throw std::invalid_argument("request body must be a JSON object");
        }
        if (!body.contains("model") || !body["model"].is_string()) {
            body["model"] = public_model_id_;
        }
        body["max_tokens"]  = 1;
        body["temperature"] = 0.0;
        body["stream"]      = false;
        OpenAIChatRequest chat_req =
            parse_chat_completion_request(body, request_limits(options_));
        ModelRegistry::Lease lease = lease_model(chat_req.model, req);
        GenerationService* service = &lease.service();
        const ninfer::GenerationObservationOptions obs{.phase_timings = true};
        PreparedRequest prepared = service->prepare(
            chat_req.generation, GenerationConsumerMode::Aggregate, obs,
            [&req] { return client_disconnected(req); });
        prepared.model_hold = std::make_shared<ModelRegistry::Lease>(std::move(lease));
        const GenerationOutcome outcome =
            service->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        res.status = 200;
        res.set_content(
            nlohmann::json{{"ok", true},
                           {"prompt_tokens", outcome.prompt_tokens},
                           {"cached_tokens", outcome.metrics.prefix_cache_hit_tokens},
                           {"elapsed_ms", outcome.metrics.prompt_wall_seconds * 1000.0}}
                .dump(),
            "application/json");
    } catch (const ApiException& ex) {
        write_openai_error(res, ex.error());
    } catch (const std::exception& ex) {
        ApiError err;
        err.status  = 400;
        err.type    = "invalid_request_error";
        err.message = ex.what();
        write_openai_error(res, err);
    }
}

void HttpServer::handle_atlas_request_cancel(const httplib::Request& req,
                                             httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const bool found     = !id.empty() && cancel_registry_.cancel(id);
    res.status           = found ? 200 : 404;
    res.set_content(nlohmann::json{{"ok", found}, {"request_id", id}, {"cancelled", found}}.dump(),
                    "application/json");
}

void HttpServer::handle_atlas_admin_cache_evict(const httplib::Request& req,
                                                httplib::Response& res) {
    if (!authorize_admin_write(req, res)) { return; }
    try {
        const nlohmann::json body =
            req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
        const std::string tier = body.value("tier", std::string("all"));
        std::uint64_t slots_erased  = 0;
        std::uint64_t files_removed = 0;
        if (tier == "vram" || tier == "ram" || tier == "all") {
            if (registry_ != nullptr && !public_model_id_.empty()) {
                if (auto lease = registry_->observe(public_model_id_)) {
                    const auto states = lease->service().slot_states();
                    for (std::uint32_t idx = 0; idx < states.size(); ++idx) {
                        try {
                            (void)lease->service().slot_erase(idx, "");
                            ++slots_erased;
                        } catch (...) {}
                    }
                    if (tier == "ram" || tier == "all") {
                        try {
                            lease->service().clear_cache();
                        } catch (...) {}
                    }
                }
            }
        }
        if (tier == "nvme" || tier == "all") {
            files_removed += scrub_atlas_cache_dir("/cache/ephemeral");
            files_removed += scrub_atlas_cache_dir("/cache/persistent");
            if (!options_.context_cache.disk_kv_path.empty()) {
                files_removed += scrub_atlas_cache_dir(options_.context_cache.disk_kv_path.string());
            }
        }
        res.status = 200;
        res.set_content(nlohmann::json{{"ok", true},
                                       {"tier", tier},
                                       {"slots_erased", slots_erased},
                                       {"files_removed", files_removed}}
                            .dump(),
                        "application/json");
    } catch (const std::exception& ex) {
        res.status = 400;
        res.set_content(nlohmann::json{{"ok", false}, {"error", ex.what()}}.dump(),
                        "application/json");
    }
}

void HttpServer::handle_atlas_admin_model_sleep(const httplib::Request& req,
                                                httplib::Response& res) {
    if (!authorize_admin_write(req, res)) { return; }
    try {
        const nlohmann::json body =
            req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
        const int level = body.value("level", 1);
        if (registry_ == nullptr || public_model_id_.empty()) {
            res.status = 503;
            res.set_content(R"({"ok":false,"error":"model registry unavailable"})",
                            "application/json");
            return;
        }
        if (level == 1) {
            bool can_suspend = false;
            if (auto lease = registry_->observe(public_model_id_)) {
                can_suspend = lease->service().engine_options().suspend.enabled;
            }
            if (can_suspend) {
                registry_->sleep(public_model_id_, /*hold=*/true, /*wait=*/false);
                res.status = 200;
                res.set_content(
                    nlohmann::json{{"ok", true}, {"level", 1}, {"effective_level", 1},
                                   {"state", "L1_SLEEP"}}
                        .dump(),
                    "application/json");
                return;
            }
            // Qwen4ExpForCausalLM does not support in-place suspend; perform full in-container
            // unload to release 100% of GPU VRAM while keeping the container alive.
            if (const auto st = registry_->status(public_model_id_); st && st->leases > 0) {
                res.status = 409;
                res.set_content(
                    R"({"ok":false,"code":"model_busy","error":"active requests running"})",
                    "application/json");
                return;
            }
            registry_->unload(public_model_id_);
            ninfer::artifact::trim_host_allocator_heap();
            res.status = 200;
            res.set_content(
                nlohmann::json{{"ok", true}, {"level", 1}, {"effective_level", 2},
                               {"state", "L2_UNLOADED"},
                               {"note", "qwen4_exp releases GPU via full in-container unload"}}
                    .dump(),
                "application/json");
            return;
        }
        if (level == 2) {
            handle_atlas_admin_model_unload(req, res);
            return;
        }
        res.status = 400;
        res.set_content(R"({"ok":false,"error":"level must be 1 or 2"})", "application/json");
    } catch (const ModelBusy& ex) {
        res.status = 409;
        res.set_content(nlohmann::json{{"ok", false}, {"code", "model_busy"}, {"error", ex.what()}}
                            .dump(),
                        "application/json");
    } catch (const std::exception& ex) {
        res.status = 400;
        res.set_content(nlohmann::json{{"ok", false}, {"error", ex.what()}}.dump(),
                        "application/json");
    }
}

void HttpServer::handle_atlas_admin_model_unload(const httplib::Request& req,
                                                 httplib::Response& res) {
    if (!authorize_admin_write(req, res)) { return; }
    try {
        if (registry_ == nullptr || public_model_id_.empty()) {
            res.status = 503;
            res.set_content(R"({"ok":false,"error":"model registry unavailable"})",
                            "application/json");
            return;
        }
        if (const auto st = registry_->status(public_model_id_); st && st->leases > 0) {
            res.status = 409;
            res.set_content(R"({"ok":false,"code":"model_busy","error":"active requests running"})",
                            "application/json");
            return;
        }
        registry_->unload(public_model_id_);
        ninfer::artifact::trim_host_allocator_heap();
        res.status = 200;
        res.set_content(nlohmann::json{{"ok", true}, {"level", 2}, {"state", "L2_UNLOADED"}}.dump(),
                        "application/json");
    } catch (const std::exception& ex) {
        res.status = 500;
        res.set_content(nlohmann::json{{"ok", false}, {"error", ex.what()}}.dump(),
                        "application/json");
    }
}

void HttpServer::handle_atlas_admin_model_wake(const httplib::Request& req,
                                               httplib::Response& res) {
    if (!authorize_admin_write(req, res)) { return; }
    try {
        if (registry_ == nullptr || public_model_id_.empty()) {
            res.status = 503;
            res.set_content(R"({"ok":false,"error":"model registry unavailable"})",
                            "application/json");
            return;
        }
        registry_->load(public_model_id_);
        res.status = 200;
        res.set_content(nlohmann::json{{"ok", true}, {"state", "L0_ACTIVE"}}.dump(),
                        "application/json");
    } catch (const std::exception& ex) {
        res.status = 500;
        res.set_content(nlohmann::json{{"ok", false}, {"error", ex.what()}}.dump(),
                        "application/json");
    }
}

// llama.cpp's GET /lora-adapters: each adapter loaded with --lora, by the id a request's `lora`
// names, with the scale a request that names none runs it at.
void HttpServer::handle_lora_adapters(const httplib::Request& req, httplib::Response& res) const {
    ModelRegistry::Lease lease;
    try {
        lease = lease_query_model(req);
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
        return;
    }
    const product::SteeringFlags& steering = lease.service().options().steering;
    nlohmann::json adapters                = nlohmann::json::array();
    for (std::size_t id = 0; id < steering.lora_adapters.size(); ++id) {
        const ninfer::LoraAdapterSource& adapter = steering.lora_adapters[id];
        adapters.push_back({{"id", id},
                            {"path", adapter.path.string()},
                            {"scale", steering.startup_lora_scale(id)}});
    }
    res.set_content(adapters.dump(), kJsonType);
}

void HttpServer::handle_props(const httplib::Request& req, httplib::Response& res) const {
    const std::string build_info =
        "ninfer " + options_.build_version +
        (options_.build_toolchain.empty() ? "" : " (" + options_.build_toolchain + ")");
    // llama.cpp's WebUI recognises a router by the role in the properties of no named model.
    const bool router = registry_->router() && !req.has_param("model");
    const auto send   = [&](nlohmann::json props) {
        if (router) {
            props["role"]            = "router";
            props["max_instances"]   = registry_->policy().models_max;
            props["models_autoload"] = registry_->policy().autoload;
        }
        // --ui-config-file: the WebUI takes these as its defaults where the user changed nothing.
        if (!options_.ui_settings.empty()) {
            props["ui_settings"] = nlohmann::json::parse(options_.ui_settings);
        }
        res.set_content(props.dump(), kJsonType);
    };
    ModelRegistry::Lease lease;
    try {
        lease = lease_query_model(req);
    } catch (const ApiException& exception) {
        if (router) {
            // No model is loaded: the fields of llama.cpp's router, which has none of its own either.
            send({{"model_alias", "ninfer-serve"},
                  {"model_path", "none"},
                  {"default_generation_settings",
                   {{"n_ctx", 0}, {"params", nlohmann::json::object()}}},
                  {"build_info", build_info},
                  {"cors_proxy_enabled", options_.webui_mcp_proxy}});
            return;
        }
        write_openai_error(res, exception.error());
        return;
    }
    GenerationService& service          = lease.service();
    const ServeOptions& options         = service.options();
    const ModelFacts facts              = model_facts(lease);
    const ninfer::SamplingPreset preset = service.sampling_defaults().for_mode(
        options.enable_thinking == false ? ninfer::SamplingMode::NonThinking
                                         : ninfer::SamplingMode::Thinking);
    const ninfer::SamplingOverrides& overrides = options.sampling_overrides;
    // llama.cpp's -1 means "no fixed cap": without --default-max-tokens each request's budget is
    // derived from its prompt and the lane share, so no single number applies.
    const int n_predict   = options.default_max_tokens.value_or(-1);
    nlohmann::json params = {
        {"n_predict", n_predict},
        {"max_tokens", n_predict},
        {"temperature", options.greedy ? 0.0F : overrides.temperature.value_or(preset.temperature)},
        {"top_k", overrides.top_k.value_or(preset.top_k)},
        {"top_p", overrides.top_p.value_or(preset.top_p)},
        {"min_p", overrides.min_p.value_or(preset.min_p)},
        {"presence_penalty", overrides.presence_penalty.value_or(preset.presence_penalty)},
        {"frequency_penalty", overrides.frequency_penalty.value_or(preset.frequency_penalty)},
    };
    params["seed"] = overrides.seed ? nlohmann::json(*overrides.seed) : nlohmann::json(-1);
    nlohmann::json props = {
        {"default_generation_settings",
         {{"n_ctx", facts.capacity.max_context},
          {"speculative",
           service.engine_options().speculative.backend != ninfer::SpeculativeBackend::None},
          {"params", std::move(params)}}},
        {"total_slots", facts.capacity.max_concurrency},
        {"model_alias", lease.model()},
        {"model_path", options.artifact_path},
        {"modalities", {{"vision", options.enable_vision}, {"audio", false}}},
        {"build_info", build_info},
        {"is_sleeping", service.residency().state == ninfer::ModelResidency::Suspended},
        {"endpoint_slots", true},
        {"endpoint_props", true},
        {"endpoint_metrics", true},
        // The WebUI ungreys its "Use llama-server proxy" option from this flag alone.
        {"cors_proxy_enabled", options_.webui_mcp_proxy},
    };
    send(std::move(props));
}

ModelDescription HttpServer::model_description(const ModelRegistry::Lease& lease) const {
    const ModelFacts facts = model_facts(lease);
    ModelDescription out{.id            = lease.model(),
                         .max_model_len = facts.max_context,
                         .vision        = facts.vision,
                         .metadata      = facts.metadata};
    if (const auto status = registry_->status(lease.model())) {
        out.status   = model_state_name(status->state);
        out.aliases  = status->aliases;
        out.draining = status->draining;
    }
    out.path = lease.service().options().artifact_path;
    return out;
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    std::vector<ModelDescription> models;
    for (const ModelStatusSnapshot& status : registry_->status()) {
        // Requests name the model, not its copies (--copies).
        if (!status.copy_of.empty()) { continue; }
        if (auto lease = registry_->observe(status.id)) {
            ModelDescription description = model_description(*lease);
            description.args             = status.arguments;
            description.failed           = status.failed;
            description.last_error       = status.last_error;
            models.push_back(std::move(description));
            continue;
        }
        models.push_back(ModelDescription{.id            = status.id,
                                          .max_model_len = status.max_context,
                                          .status        = model_state_name(status.state),
                                          .loaded_facts = false,
                                          .args         = status.arguments,
                                          .aliases      = status.aliases,
                                          .failed       = status.failed,
                                          .last_error   = status.last_error});
    }
    res.set_content(make_models_list(models, unix_time_now()), kJsonType);
}

namespace {

nlohmann::json residency_transition_json(const ninfer::ResidencyTransition& transition) {
    return nlohmann::json{{"ms", transition.seconds * 1000.0},
                          {"state_bytes", transition.state_bytes},
                          {"state_ms", transition.state_seconds * 1000.0},
                          {"weight_bytes", transition.weight_bytes},
                          {"weight_ms", transition.weight_seconds * 1000.0},
                          {"artifact_read_bytes", transition.artifact_read_bytes}};
}

nlohmann::json residency_json(const std::string& model, const ninfer::ResidencyStatus& status) {
    nlohmann::json out{
        {"object", "model.residency"},
        {"model", model},
        {"enabled", status.enabled},
        {"state", status.state == ninfer::ModelResidency::Suspended ? "suspended" : "resident"},
        {"auto_resume", status.auto_resume},
        {"releasable_device_bytes", status.releasable_device_bytes},
        {"host_snapshot_bytes", status.host_snapshot_bytes},
        {"host_reserved_bytes", status.host_reserved_bytes},
        {"suspend_count", status.suspend_count},
        {"resume_count", status.resume_count},
        {"last_suspend", status.last_suspend ? residency_transition_json(*status.last_suspend)
                                             : nlohmann::json(nullptr)},
        {"last_resume", status.last_resume ? residency_transition_json(*status.last_resume)
                                           : nlohmann::json(nullptr)},
        {"last_error", status.last_error.empty() ? nlohmann::json(nullptr)
                                                 : nlohmann::json(status.last_error)}};
    return out;
}

} // namespace

void HttpServer::handle_model_residency(const httplib::Request& req,
                                        httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_->resolve(id);
    if (!resolved) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    if (auto lease = registry_->observe(*resolved)) {
        nlohmann::json out = residency_json(*resolved, lease->service().residency());
        out["status"]      = model_state_name(registry_->status(*resolved)->state);
        res.set_content(out.dump(), kJsonType);
        return;
    }
    res.set_content(nlohmann::json{{"object", "model.residency"},
                                   {"model", *resolved},
                                   {"status", "unloaded"},
                                   {"state", "unloaded"}}
                        .dump(),
                    kJsonType);
}

namespace {

void fail_residency(httplib::Response& res, int status, std::string code, std::string message) {
    ApiError error;
    error.status  = status;
    error.type    = status >= 500 ? "server_error" : "invalid_request_error";
    error.code    = std::move(code);
    error.message = std::move(message);
    write_openai_error(res, error);
}

} // namespace

void HttpServer::handle_model_suspend(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_->resolve(id);
    if (!resolved) {
        fail_residency(res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    std::optional<bool> auto_resume;
    try {
        const nlohmann::json body =
            req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
        if (!body.is_object()) { throw std::invalid_argument("body is not an object"); }
        for (const auto& [key, value] : body.items()) {
            if (key != "auto_resume" || !value.is_boolean()) {
                throw std::invalid_argument("unexpected field");
            }
            auto_resume = value.get<bool>();
        }
    } catch (const std::exception&) {
        fail_residency(res, 400, "invalid_request",
                       "request body must be a JSON object with at most a boolean auto_resume");
        return;
    }
    try {
        // Held when the body says so, or the model was started with --no-auto-resume.
        bool hold = auto_resume.has_value() && !*auto_resume;
        if (!auto_resume) {
            if (auto lease = registry_->observe(*resolved)) {
                hold = !lease->service().engine_options().suspend.auto_resume;
            }
        }
        registry_->sleep(*resolved, hold, /*wait=*/false);
        handle_model_residency(req, res);
    } catch (const ModelBusy& error) {
        fail_residency(res, 409, "model_busy", error.what());
    } catch (const ModelNotLoaded& error) {
        fail_residency(res, 400, "model_suspend_unavailable", error.what());
    } catch (const ninfer::RequestError& error) {
        if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
            fail_residency(res, 409, "model_busy", error.what());
        } else {
            fail_residency(res, 503, "model_unavailable", error.what());
        }
    } catch (const std::invalid_argument& error) {
        fail_residency(res, 400, "model_suspend_disabled", error.what());
    } catch (const std::exception& error) {
        fail_residency(res, 500, "model_residency_error", error.what());
    }
}

void HttpServer::handle_model_resume(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_->resolve(id);
    if (!resolved) {
        fail_residency(res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    if (!req.body.empty()) {
        try {
            const nlohmann::json body = nlohmann::json::parse(req.body);
            if (!body.is_object() || !body.empty()) {
                throw std::invalid_argument("unexpected body");
            }
        } catch (const std::exception&) {
            fail_residency(res, 400, "invalid_request", "request body must be empty or {}");
            return;
        }
    }
    try {
        registry_->load(*resolved);
        handle_model_residency(req, res);
    } catch (const ModelLoadFailed& error) {
        fail_residency(res, 500, "model_residency_error", error.what());
    } catch (const std::exception& error) {
        fail_residency(res, 500, "model_residency_error", error.what());
    }
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_->resolve(id);
    if (!resolved) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    if (auto lease = registry_->observe(*resolved)) {
        res.set_content(make_model_object(model_description(*lease), unix_time_now()), kJsonType);
        return;
    }
    const auto status = registry_->status(*resolved);
    res.set_content(make_model_object(ModelDescription{.id            = *resolved,
                                                       .max_model_len = status->max_context,
                                                       .status = model_state_name(status->state),
                                                       .loaded_facts = false,
                                                       .args         = status->arguments,
                                                       .aliases      = status->aliases,
                                                       .failed       = status->failed,
                                                       .last_error   = status->last_error},
                                      unix_time_now()),
                    kJsonType);
}

ModelRegistry::Lease HttpServer::lease_model(std::string_view model, const httplib::Request& req,
                                             const GenerationRequest* request) const {
    std::optional<bool> autoload;
    if (req.has_param("autoload")) {
        const std::string value = req.get_param_value("autoload");
        autoload                = value == "1" || value == "true";
    }
    try {
        std::vector<PrefixMark> marks;
        if (request != nullptr && registry_->has_copies(model)) {
            marks = conversation_marks(*request);
        }
        ModelRegistry::Lease lease = registry_->acquire(
            model, autoload, marks, [&req] { return client_disconnected(req); });
        (void)model_facts(lease);
        return lease;
    } catch (const ModelUnknown& error) {
        ApiError api;
        api.status  = 404;
        api.param   = "model";
        api.code    = "model_not_found";
        api.message = error.what();
        throw ApiException(std::move(api));
    } catch (const ModelNotLoaded& error) {
        ApiError api;
        api.status  = 503;
        api.type    = "server_error";
        api.param   = "model";
        api.code    = "model_not_loaded";
        api.message = error.what();
        throw ApiException(std::move(api));
    } catch (const ModelLoadFailed& error) {
        ApiError api;
        api.status  = 503;
        api.type    = "server_error";
        api.param   = "model";
        api.code    = "model_load_failed";
        api.message = error.what();
        throw ApiException(std::move(api));
    } catch (const ModelWaitCancelled& error) {
        ApiError api;
        api.status  = 499;
        api.type    = "request_cancelled";
        api.code    = "client_disconnected";
        api.message = error.what();
        throw ApiException(std::move(api));
    }
}

std::string HttpServer::anthropic_model(const std::string& requested) const {
    return registry_->resolve(requested) ? requested : std::string();
}

ModelRegistry::Lease HttpServer::lease_query_model(const httplib::Request& req) const {
    const std::string model = req.has_param("model") ? req.get_param_value("model") : std::string();
    // Observing a model never loads or wakes it (llama.cpp exempts these endpoints too): a sleeping
    // model reports its state as it is.
    try {
        if (auto lease = registry_->observe(model)) { return std::move(*lease); }
    } catch (const ModelUnknown& error) {
        ApiError api;
        api.status  = 404;
        api.param   = "model";
        api.code    = "model_not_found";
        api.message = error.what();
        throw ApiException(std::move(api));
    }
    ApiError api;
    api.status  = 503;
    api.type    = "server_error";
    api.param   = "model";
    api.code    = "model_not_loaded";
    api.message = model.empty() ? "no model is loaded; name one with ?model="
                                : "model '" + model + "' is not loaded";
    throw ApiException(std::move(api));
}

HttpServer::ModelFacts HttpServer::model_facts(const ModelRegistry::Lease& lease) const {
    GenerationService& service = lease.service();
    {
        std::lock_guard lock(facts_mutex_);
        const auto found = facts_.find(lease.instance());
        if (found != facts_.end() && found->second.service == &service) { return found->second; }
    }
    // memory_summary() takes the Engine execution lock: computed once per Engine instance.
    ModelFacts facts;
    facts.service                      = &service;
    facts.metadata                     = service.model_metadata();
    facts.vision                       = service.engine_options().enable_vision;
    facts.max_context                  = service.options().max_context;
    const ninfer::MemorySummary memory = service.memory_summary();
    facts.capacity = make_load_capacity(lease.model(), service.engine_options(), memory);
    request_jsonl_.write_server_start(service.options(), service.engine_options(),
                                      service.sampling_defaults(), lease.model(),
                                      service.load_summary(), memory);
    std::lock_guard lock(facts_mutex_);
    facts_[lease.instance()] = facts;
    return facts;
}

void HttpServer::handle_router_models(const httplib::Request& req, httplib::Response& res) const {
    handle_models(req, res);
}

void HttpServer::handle_models_action(const httplib::Request& req, httplib::Response& res,
                                      std::string_view action) {
    std::string model;
    try {
        const nlohmann::json body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        if (!body.is_object() || !body.contains("model") || !body.at("model").is_string()) {
            throw std::invalid_argument("model");
        }
        model = body.at("model").get<std::string>();
    } catch (const std::exception&) {
        fail_residency(res, 400, "invalid_request",
                       "request body must be a JSON object with a string model");
        return;
    }
    const auto resolved = registry_->resolve(model);
    if (!resolved) {
        fail_residency(res, 404, "model_not_found", "model '" + model + "' not found");
        return;
    }
    try {
        if (action == "load") {
            registry_->load(*resolved);
        } else if (action == "unload") {
            registry_->unload(*resolved);
        } else {
            registry_->sleep(*resolved, false, /*wait=*/false);
        }
        res.set_content(R"({"success":true})", kJsonType);
    } catch (const ModelBusy& error) {
        fail_residency(res, 409, "model_busy", error.what());
    } catch (const ModelNotLoaded& error) {
        fail_residency(res, 400, "model_not_loaded", error.what());
    } catch (const ModelLoadFailed& error) {
        fail_residency(res, 500, "model_load_failed", error.what());
    } catch (const std::exception& error) {
        fail_residency(res, 500, "model_residency_error", error.what());
    }
}

void HttpServer::handle_models_sse(const httplib::Request&, httplib::Response& res) {
    prepare_sse_response(res);
    auto cursor = std::make_shared<std::uint64_t>(0);
    res.set_chunked_content_provider(
        kEventStreamType, [this, cursor](std::size_t, httplib::DataSink& sink) -> bool {
            std::vector<ModelEvent> events;
            *cursor = registry_->events(*cursor, std::chrono::seconds(5), events);
            std::string out;
            for (const ModelEvent& event : events) {
                nlohmann::json data{{"status", model_state_name(event.state)}};
                if (event.failed) {
                    data["failed"] = true;
                    data["error"]  = event.error;
                }
                out += "data: " +
                       nlohmann::json{{"model", event.model},
                                      {"event", "model_status"},
                                      {"data", std::move(data)}}
                           .dump() +
                       "\n\n";
            }
            if (out.empty()) { out = ": keep-alive\n\n"; }
            return sink.write(out.data(), out.size());
        });
}

bool HttpServer::bind() {
    const int admin_port = effective_admin_port();
    return server_.bind_to_port(options_.host, options_.port) &&
           (admin_port == 0 ||
            stats_server_.bind_to_port(effective_admin_host(), admin_port));
}

void HttpServer::start_stats_listener() {
    if (effective_admin_port() == 0 || stats_listener_.joinable()) { return; }
    stats_listener_ = std::thread([this] {
        try {
            (void)stats_server_.listen_after_bind();
        } catch (const std::exception&) {}
    });
}

void HttpServer::stop_stats_listener() {
    if (!stats_listener_.joinable()) { return; }
    stats_server_.stop();
    stats_listener_.join();
}

void HttpServer::start_serving_during_startup() {
    if (startup_listener_.joinable()) {
        throw std::logic_error("HTTP startup listener is already running");
    }

    // The readiness gate lives in register_routes()'s single pre-routing handler, ahead of the
    // API-key check -- not here, so starting this listener never replaces (and thereby drops) the
    // auth/request-ID middleware for the remainder of the process's life.
    start_stats_listener();
    startup_listener_ = std::thread([this] {
        // listen_after_bind() blocks here for the whole life of the server, spanning the switch
        // from 503 to serving. stop() is what ends it. It can also throw before ever reaching
        // that loop -- the task queue's thread pool spawns its worker threads here, and
        // std::thread's constructor throws std::system_error under resource exhaustion. An
        // exception escaping a thread function is std::terminate, so it is caught and folded into
        // the same false result a synchronous listen() failure already produces.
        bool result = false;
        try {
            result = server_.listen_after_bind();
        } catch (const std::exception&) {
        }
        startup_listener_result_.store(result, std::memory_order_release);
    });
}

bool HttpServer::await_startup_listener() {
    if (startup_listener_.joinable()) { startup_listener_.join(); }
    return startup_listener_result_.load(std::memory_order_acquire);
}

void HttpServer::attach(ModelRegistry& registry) {
    if (registry_ != nullptr) { throw std::logic_error("HTTP model registry is already attached"); }
    registry_ = &registry;
    if (!registry.router()) { public_model_id_ = registry.status().front().id; }
    attached_at_ = std::chrono::steady_clock::now();
    // The server_start record of every model already loaded; later loads write theirs when a
    // request first leases them (model_facts).
    for (const ModelStatusSnapshot& status : registry.status()) {
        if (auto lease = registry.observe(status.id)) { (void)model_facts(*lease); }
    }
    initialize_atlas_runtime_knobs(options_);
    // Release: everything above must be visible to a handler that observes ready_ as true. This is
    // the only write, and handlers acquire it in the pre-routing guard before touching registry_.
    ready_.store(true, std::memory_order_release);
}

// ENGINE WATCH. After an Engine-wide failure the Engine fails every queued request and refuses
// every new one, but never recovers, while /v1/models keeps answering: a single-model server would
// stay up as a dead endpoint. The watch polls the model while listen() runs and stops the accept
// loop the first time its Engine has failed, so main() exits with status 2 and a supervisor reloads
// the model. A router instead unloads a failed model, which its next request loads again.
void HttpServer::run_engine_watch() {
    constexpr auto kInterval = std::chrono::milliseconds(250);
    for (;;) {
        {
            std::unique_lock lock(watch_mutex_);
            if (watch_cv_.wait_for(lock, kInterval, [this] { return watch_stopping_; })) { return; }
        }
        // A model's copies (--copies) fail one by one: requests go to the others until none is
        // left.
        bool failed = false;
        try {
            for (const ModelStatusSnapshot& status : registry_->status()) {
                auto lease = registry_->observe(status.id);
                if (!lease) { continue; }
                failed = lease->service().has_failed();
                if (!failed) { break; }
            }
        } catch (...) { failed = false; }
        if (failed) {
            engine_failed_.store(true, std::memory_order_release);
            operational_log_.engine_failure();
            server_.stop();
            return;
        }
    }
}

void HttpServer::stop_engine_watch() {
    if (!watch_thread_.joinable()) { return; }
    {
        std::lock_guard lock(watch_mutex_);
        watch_stopping_ = true;
    }
    watch_cv_.notify_one();
    watch_thread_.join();
}

bool HttpServer::listen() {
    if (registry_ == nullptr) { throw std::logic_error("HTTP model registry is not attached"); }
    if (!registry_->router() && public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (console_stats_) { console_stats_->show(); }
    try {
        start_stats_listener();
        if (options_.log_stats_interval_ms != 0) {
            stats_stopping_ = false;
            stats_thread_   = std::thread([this] { run_stats_reporter(); });
        }
        if (!registry_->router()) {
            watch_stopping_ = false;
            watch_thread_   = std::thread([this] { run_engine_watch(); });
        }
        // When the startup listener is running, the accept loop is already live on its thread and
        // has been since bind(); calling listen_after_bind() again would try to accept on the same
        // socket from two threads. Wait for that loop instead.
        const bool result =
            startup_listener_.joinable() ? await_startup_listener() : server_.listen_after_bind();
        stop_engine_watch();
        stop_stats_listener();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_engine_watch();
        stop_stats_listener();
        stop_stats_reporter();
        // Stop and join the startup listener before this exception unwinds past us. attach() has
        // already run by the time listen() can be called, so that thread is live against
        // registry_; the caller (main.cpp) destroys the attached registry, constructed after this
        // HttpServer, before this object -- leaving that thread dereferencing a dangling pointer
        // for however long stack unwinding takes if it is still running then.
        if (startup_listener_.joinable()) {
            server_.stop();
            startup_listener_.join();
        }
        throw;
    }
}

void HttpServer::stop() {
    foreground_preempt_.stop();
    stats_server_.stop();
    server_.stop();
    if (registry_ != nullptr) {
        registry_->for_each_service(
            [](const std::string&, GenerationService& service) { service.stop(); });
        registry_->stop();
    }
}

HttpServer::~HttpServer() {
    stop_stats_listener();
    if (startup_listener_.joinable()) {
        server_.stop();
        startup_listener_.join();
    }
    stop_stats_reporter();
}

} // namespace ninfer::serve
