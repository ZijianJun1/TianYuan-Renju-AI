#include <jni.h>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "renju_engine.h"

namespace {

std::string searchResultToJson(const RenjuSearchResult& r) {
    std::ostringstream os;
    os << "{";
    os << "\"bestR\":" << r.best_r << ",";
    os << "\"bestC\":" << r.best_c << ",";
    os << "\"blackWinProb\":" << r.black_win_prob << ",";
    os << "\"wdlBlack\":" << r.wdl_black << ",";
    os << "\"wdlDraw\":" << r.wdl_draw << ",";
    os << "\"wdlWhite\":" << r.wdl_white << ",";
    os << "\"bestPolicyPrior\":" << r.best_policy_prior << ",";
    os << "\"estMovesLeft\":" << r.est_moves_left << ",";
    os << "\"bookHit\":" << (r.book_hit != 0 ? "true" : "false") << ",";
    os << "\"depthReached\":" << r.depth_reached << ",";
    os << "\"nodes\":" << r.nodes << ",";
    os << "\"elapsedMs\":" << r.elapsed_ms << ",";
    os << "\"statusCode\":" << r.status_code << ",";
    os << "\"pv\":[";
    for (int i = 0; i < r.pv_len && i < 16; ++i) {
        if (i > 0) os << ",";
        os << "[" << r.pv_r[i] << "," << r.pv_c[i] << "]";
    }
    os << "],\"candidates\":[";
    for (int i = 0; i < r.cand_count && i < 5; ++i) {
        if (i > 0) os << ",";
        const auto& c = r.candidates[i];
        os << "{\"r\":" << c.r << ",\"c\":" << c.c
           << ",\"winProb\":" << c.win_prob
           << ",\"policyPrior\":" << c.policy_prior
           << ",\"threatOwn\":" << c.threat_own << ",\"pv\":[";
        for (int j = 0; j < c.pv_len && j < 8; ++j) {
            if (j > 0) os << ",";
            os << "[" << c.pv_r[j] << "," << c.pv_c[j] << "]";
        }
        os << "]}";
    }
    os << "]}";
    return os.str();
}

} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeInit(JNIEnv*, jclass) {
    renju_init();
}

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeClearTt(JNIEnv*, jclass) {
    renju_clear_tt();
}

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeRequestStop(JNIEnv*, jclass) {
    renju_request_stop();
}

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeClearStop(JNIEnv*, jclass) {
    renju_clear_stop();
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeSetWeights(
    JNIEnv* env, jclass, jint slot, jfloatArray weights
) {
    if (!weights) return 0;
    jsize len = env->GetArrayLength(weights);
    if (len < RENJU_V4_WEIGHT_COUNT) return 0;
    jfloat* ptr = env->GetFloatArrayElements(weights, nullptr);
    renju_v4_set_weights(slot, ptr);
    env->ReleaseFloatArrayElements(weights, ptr, JNI_ABORT);
    return 1;
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeImportBook(
    JNIEnv* env, jclass, jlongArray keys, jintArray pos, jintArray visits, jdoubleArray scores
) {
    if (!keys || !pos || !visits || !scores) return 0;
    jsize n = env->GetArrayLength(keys);
    if (n <= 0) return 0;
    jlong* kp = env->GetLongArrayElements(keys, nullptr);
    jint* pp = env->GetIntArrayElements(pos, nullptr);
    jint* vp = env->GetIntArrayElements(visits, nullptr);
    jdouble* sp = env->GetDoubleArrayElements(scores, nullptr);
    std::vector<uint64_t> uk(n);
    for (jsize i = 0; i < n; ++i) uk[i] = static_cast<uint64_t>(kp[i]);
    renju_book_import(uk.data(), pp, vp, sp, static_cast<int32_t>(n));
    env->ReleaseLongArrayElements(keys, kp, JNI_ABORT);
    env->ReleaseIntArrayElements(pos, pp, JNI_ABORT);
    env->ReleaseIntArrayElements(visits, vp, JNI_ABORT);
    env->ReleaseDoubleArrayElements(scores, sp, JNI_ABORT);
    return renju_book_size();
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMergeBook(
    JNIEnv* env, jclass, jlongArray keys, jintArray pos, jintArray visits, jdoubleArray scores
) {
    if (!keys || !pos || !visits || !scores) return 0;
    jsize n = env->GetArrayLength(keys);
    if (n <= 0) return 0;
    jlong* kp = env->GetLongArrayElements(keys, nullptr);
    jint* pp = env->GetIntArrayElements(pos, nullptr);
    jint* vp = env->GetIntArrayElements(visits, nullptr);
    jdouble* sp = env->GetDoubleArrayElements(scores, nullptr);
    std::vector<uint64_t> uk(n);
    for (jsize i = 0; i < n; ++i) uk[i] = static_cast<uint64_t>(kp[i]);
    renju_book_merge(uk.data(), pp, vp, sp, static_cast<int32_t>(n));
    env->ReleaseLongArrayElements(keys, kp, JNI_ABORT);
    env->ReleaseIntArrayElements(pos, pp, JNI_ABORT);
    env->ReleaseIntArrayElements(visits, vp, JNI_ABORT);
    env->ReleaseDoubleArrayElements(scores, sp, JNI_ABORT);
    return renju_book_size();
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeBookSize(JNIEnv*, jclass) {
    return renju_book_size();
}

JNIEXPORT jintArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeBookLookup(
    JNIEnv* env, jclass, jbyteArray grid, jint turn, jint renjuRule
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    int32_t out_pos = -1, out_visits = 0;
    double out_score = 0.5;
    int32_t hit = renju_book_lookup(reinterpret_cast<const int8_t*>(gp), turn, renjuRule, &out_pos, &out_score, &out_visits);
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    jint res[4] = {hit, out_pos, out_visits, static_cast<jint>(out_score * 10000.0)};
    jintArray arr = env->NewIntArray(4);
    env->SetIntArrayRegion(arr, 0, 4, res);
    return arr;
}

JNIEXPORT jbyteArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeGetAllForbidden(
    JNIEnv* env, jclass, jbyteArray grid
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    int8_t out_map[225]{};
    renju_get_all_forbidden(reinterpret_cast<const int8_t*>(gp), out_map);
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    jbyteArray res = env->NewByteArray(225);
    env->SetByteArrayRegion(res, 0, 225, reinterpret_cast<const jbyte*>(out_map));
    return res;
}

JNIEXPORT jintArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeGetForbiddenDetail(
    JNIEnv* env, jclass, jbyteArray grid, jint r, jint c
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    RenjuForbiddenDetail det{};
    renju_get_forbidden_detail(reinterpret_cast<const int8_t*>(gp), r, c, &det);
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    std::vector<jint> buf;
    buf.push_back(det.forbidden_type);
    buf.push_back(det.segment_count);
    for (int i = 0; i < det.segment_count && i < 8; ++i) {
        buf.push_back(det.segments[i].r1);
        buf.push_back(det.segments[i].c1);
        buf.push_back(det.segments[i].r2);
        buf.push_back(det.segments[i].c2);
        buf.push_back(det.segments[i].kind);
    }
    jintArray res = env->NewIntArray(static_cast<jsize>(buf.size()));
    env->SetIntArrayRegion(res, 0, static_cast<jsize>(buf.size()), buf.data());
    return res;
}

JNIEXPORT jintArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeCheckWin(
    JNIEnv* env, jclass, jbyteArray grid, jint r, jint c, jint color, jint renjuRule, jint exactFive
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    int32_t out_r[5]{}, out_c[5]{};
    int32_t won = renju_check_win(reinterpret_cast<const int8_t*>(gp), r, c, color, renjuRule, exactFive, out_r, out_c);
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    jint res[11]{};
    res[0] = won;
    for (int i = 0; i < 5; ++i) {
        res[1 + i * 2] = out_r[i];
        res[2 + i * 2] = out_c[i];
    }
    jintArray arr = env->NewIntArray(11);
    env->SetIntArrayRegion(arr, 0, 11, res);
    return arr;
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeIdentifyOpening(
    JNIEnv* env, jclass, jintArray movesR, jintArray movesC, jint count
) {
    jint* rp = env->GetIntArrayElements(movesR, nullptr);
    jint* cp = env->GetIntArrayElements(movesC, nullptr);
    int32_t idx = renju_identify_opening(rp, cp, count);
    env->ReleaseIntArrayElements(movesR, rp, JNI_ABORT);
    env->ReleaseIntArrayElements(movesC, cp, JNI_ABORT);
    return idx;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeEvalWdl(
    JNIEnv* env, jclass, jbyteArray grid, jint moveCount, jint turn, jint renjuRule, jint slot
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    double wdl[3] = {0.5, 0.04, 0.46};
    renju_v4_eval_wdl(reinterpret_cast<const int8_t*>(gp), moveCount, turn, renjuRule, slot, wdl);
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    jdoubleArray arr = env->NewDoubleArray(3);
    env->SetDoubleArrayRegion(arr, 0, 3, wdl);
    return arr;
}

JNIEXPORT jintArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeSolveTactical(
    JNIEnv* env, jclass, jbyteArray grid, jint attacker, jint renjuRule, jint vcfPlies, jint vctPlies
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    int32_t pvr[16]{}, pvc[16]{};
    int32_t kind = 0; // 0=none, 3=vcf, 4=vct
    int32_t len = 0;
    if (vcfPlies > 0) {
        len = renju_solve_vcf(reinterpret_cast<const int8_t*>(gp), attacker, renjuRule, vcfPlies, 45000, pvr, pvc, 16);
        if (len > 0) kind = 3;
    }
    if (len <= 0 && vctPlies > 0) {
        len = renju_solve_dfpn_vct(reinterpret_cast<const int8_t*>(gp), attacker, renjuRule, vctPlies, 65000, pvr, pvc, 16);
        if (len > 0) kind = 4;
    }
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    std::vector<jint> buf;
    buf.push_back(kind);
    buf.push_back(len);
    for (int i = 0; i < len && i < 16; ++i) {
        buf.push_back(pvr[i]);
        buf.push_back(pvc[i]);
    }
    jintArray arr = env->NewIntArray(static_cast<jsize>(buf.size()));
    env->SetIntArrayRegion(arr, 0, static_cast<jsize>(buf.size()), buf.data());
    return arr;
}

JNIEXPORT jintArray JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeGetTacticalHotspots(
    JNIEnv* env, jclass, jbyteArray grid, jint color, jint renjuRule, jint maxOut
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    int cap = (maxOut > 0 && maxOut <= 24) ? maxOut : 8;
    int32_t out_pos[24]{};
    int32_t cnt = renju_get_tactical_hotspots(reinterpret_cast<const int8_t*>(gp), color, renjuRule, out_pos, cap);
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    jintArray arr = env->NewIntArray(cnt);
    if (cnt > 0) env->SetIntArrayRegion(arr, 0, cnt, out_pos);
    return arr;
}

JNIEXPORT jstring JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeSearchJson(
    JNIEnv* env, jclass,
    jbyteArray grid, jint moveCount, jint color, jint renjuRule, jint centerFirst,
    jint maxDepth, jint width, jint vcfPlies, jint vctPlies,
    jint softMs, jint hardMs, jint styleCode, jint slot, jint jitter
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    RenjuSearchResult res{};
    renju_search(
        reinterpret_cast<const int8_t*>(gp),
        moveCount, color, renjuRule, centerFirst,
        maxDepth, width, vcfPlies, vctPlies,
        softMs, hardMs, styleCode, slot, jitter, &res
    );
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    std::string js = searchResultToJson(res);
    return env->NewStringUTF(js.c_str());
}

// ============================================================================
// AlphaRenju 7.0 Apex: Incremental NNUE & Native C++20 Batched DAG-MCTS JNI
// ============================================================================
JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeLoadNnueBytes(
    JNIEnv* env, jclass, jbyteArray data
) {
    if (!data) return 0;
    jsize len = env->GetArrayLength(data);
    if (len <= 20) return 0;
    jbyte* ptr = env->GetByteArrayElements(data, nullptr);
    int32_t ok = renju_nnue_load_bytes(reinterpret_cast<const uint8_t*>(ptr), static_cast<int32_t>(len));
    env->ReleaseByteArrayElements(data, ptr, JNI_ABORT);
    return ok;
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeNnueIsLoaded(
    JNIEnv*, jclass, jint renjuRule
) {
    return renju_nnue_is_loaded(renjuRule);
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsCreate(
    JNIEnv*, jclass, jint cachePow2
) {
    return renju_mcts_create(cachePow2);
}

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsReset(
    JNIEnv*, jclass, jint handle, jint clearCache
) {
    renju_mcts_reset(handle, clearCache);
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsBegin(
    JNIEnv* env, jclass, jint handle, jbyteArray grid, jint moveCount, jint turn,
    jint renjuRule, jint exactFive, jint freestyleStm, jlong modelSig,
    jint styleCode, jint rootWidth, jdouble cPuct, jdouble fpuRed, jint enableTreeVcf
) {
    jbyte* gp = env->GetByteArrayElements(grid, nullptr);
    int32_t reused = renju_mcts_begin(
        handle, reinterpret_cast<const int8_t*>(gp), moveCount, turn,
        renjuRule, exactFive, freestyleStm, static_cast<uint64_t>(modelSig),
        styleCode, rootWidth, cPuct, fpuRed, enableTreeVcf
    );
    env->ReleaseByteArrayElements(grid, gp, JNI_ABORT);
    return reused;
}

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsFilterRoot(
    JNIEnv* env, jclass, jint handle, jintArray allowed, jintArray inject
) {
    jint* ap = allowed ? env->GetIntArrayElements(allowed, nullptr) : nullptr;
    jsize ac = allowed ? env->GetArrayLength(allowed) : 0;
    jint* ip = inject ? env->GetIntArrayElements(inject, nullptr) : nullptr;
    jsize ic = inject ? env->GetArrayLength(inject) : 0;
    renju_mcts_filter_root(handle, ap, static_cast<int32_t>(ac), ip, static_cast<int32_t>(ic));
    if (ap) env->ReleaseIntArrayElements(allowed, ap, JNI_ABORT);
    if (ip) env->ReleaseIntArrayElements(inject, ip, JNI_ABORT);
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsCollectBatch(
    JNIEnv* env, jclass, jint handle, jint maxBatch, jint maxTotalSteps,
    jfloatArray outX16, jbyteArray outTurns
) {
    jfloat* xp = outX16 ? env->GetFloatArrayElements(outX16, nullptr) : nullptr;
    jbyte* tp = outTurns ? env->GetByteArrayElements(outTurns, nullptr) : nullptr;
    int32_t n = renju_mcts_collect_batch(handle, maxBatch, maxTotalSteps, xp, reinterpret_cast<int8_t*>(tp));
    if (xp) env->ReleaseFloatArrayElements(outX16, xp, 0);
    if (tp) env->ReleaseByteArrayElements(outTurns, tp, 0);
    return n;
}

JNIEXPORT void JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsSubmitBatch(
    JNIEnv* env, jclass, jint handle, jint batchN,
    jfloatArray polProbs, jfloatArray wdlBlack, jfloatArray movesLeft
) {
    if (batchN <= 0 || !polProbs || !wdlBlack || !movesLeft) return;
    jfloat* pp = env->GetFloatArrayElements(polProbs, nullptr);
    jfloat* wp = env->GetFloatArrayElements(wdlBlack, nullptr);
    jfloat* mp = env->GetFloatArrayElements(movesLeft, nullptr);
    renju_mcts_submit_batch(handle, batchN, pp, wp, mp);
    env->ReleaseFloatArrayElements(polProbs, pp, JNI_ABORT);
    env->ReleaseFloatArrayElements(wdlBlack, wp, JNI_ABORT);
    env->ReleaseFloatArrayElements(movesLeft, mp, JNI_ABORT);
}

JNIEXPORT jint JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsShouldExtend(
    JNIEnv*, jclass, jint handle
) {
    return renju_mcts_should_extend(handle);
}

JNIEXPORT jstring JNICALL
Java_com_tianyuan_renju_tianyuan_1mobile_RenjuNativeBridge_nativeMctsExtractJson(
    JNIEnv* env, jclass, jint handle, jint jitter, jint elapsedMs
) {
    RenjuSearchResult res{};
    RenjuMctsStats st{};
    renju_mcts_extract(handle, jitter, &res, &st);
    res.elapsed_ms = elapsedMs > 0 ? elapsedMs : 1;
    std::string js = searchResultToJson(res);
    return env->NewStringUTF(js.c_str());
}

} // extern "C"
