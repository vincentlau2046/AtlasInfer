ninfer_add_test(atlas_host_weight_evictor_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_weight_evictor.cpp"
  LIBRARIES ninfer_artifact)

ninfer_add_test(atlas_quartet_tier_planner_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_quartet_tier_planner.cpp"
  LIBRARIES ninfer_core)

ninfer_add_op_test(atlas_qsa_anchor_kv_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_anchor_kv.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(atlas_qwen4_shared_kv_pool_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_shared_kv_pool.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test(atlas_qwen4_vram_prefix_tree_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_vram_prefix_tree.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(atlas_tool_loop_guard_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_loop_guard.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(atlas_specstitch_clean_turn_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_specstitch_clean_turn.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(atlas_storage_io_telemetry_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_storage_io_telemetry.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(atlas_concurrency_policy_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_concurrency_policy.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(atlas_runtime_knobs_and_fingerprint_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_knobs_and_fingerprint.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(atlas_profile_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_atlas_profile.cpp"
  LIBRARIES ninfer_serve)
