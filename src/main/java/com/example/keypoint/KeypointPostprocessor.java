package com.example.keypoint;

import java.util.ArrayList;
import java.util.List;

/**
 * 关键点后处理（支持多种输出格式）：
 *   REGRESSION   —— [K, 2]  每行 (x, y)
 *   REGRESSION_3 —— [K, 3]  每行 (x, y, score)，score 忽略
 *   HEATMAP      —— [K, H, W] 逐通道 argmax
 *   YOLO_FLAT    —— [1, N]  扁平化，例如 [cx, cy, w, h, conf, cls, kpx, kpy]
 *                  我们只关心末尾的 (kpx, kpy)，即索引 6、7
 */
public class KeypointPostprocessor {

    public enum OutputFormat {
        REGRESSION,
        REGRESSION_3,
        HEATMAP,
        YOLO_FLAT
    }

    private final OutputFormat format;
    private final int numKeypoints;

    public KeypointPostprocessor(OutputFormat format, int numKeypoints) {
        this.format = format;
        this.numKeypoints = numKeypoints;
    }

    /** 自动探测：根据去掉 batch 后的 shape 猜格式。 */
    public static KeypointPostprocessor autoDetect(long[] shapeNoBatch,
                                                    OutputFormat hint,
                                                    int hintNum) {
        OutputFormat fmt = hint;
        int k = hintNum;

        if (shapeNoBatch != null && shapeNoBatch.length > 0) {
            // [1, N] —— 扁平化 1 条检测，N 个标量（典型 YOLO 输出）
            if (shapeNoBatch.length == 2 && shapeNoBatch[0] == 1) {
                if (fmt == null) fmt = OutputFormat.YOLO_FLAT;
                if (k <= 0) {
                    // 常见布局：前 4 个是 bbox (cx,cy,w,h)，后 2 个 conf/cls，再后面是 keypoint 的 (x,y)
                    // 于是 keypoint 数量 = (N - 6) / 2；若正好 8 则只有 1 个 keypoint
                    long extra = shapeNoBatch[1] - 6;
                    if (extra > 0 && extra % 2 == 0) k = (int) extra / 2;
                    else k = 1;
                }
            } else if (shapeNoBatch.length == 2) {
                long cols = shapeNoBatch[1];
                if (cols == 2) {
                    if (fmt == null) fmt = OutputFormat.REGRESSION;
                    if (k <= 0) k = (int) shapeNoBatch[0];
                } else if (cols >= 4 && cols % 2 == 0) {
                    // [K, N*2] —— K 个物体，每 2 列 1 个 keypoint
                    if (fmt == null) fmt = OutputFormat.YOLO_FLAT;
                    if (k <= 0) k = (int) ((cols - 4) / 2);
                } else if (cols == 3) {
                    if (fmt == null) fmt = OutputFormat.REGRESSION_3;
                    if (k <= 0) k = (int) shapeNoBatch[0];
                }
            } else if (shapeNoBatch.length == 3) {
                if (fmt == null) fmt = OutputFormat.HEATMAP;
                if (k <= 0) k = (int) shapeNoBatch[0];
            }
        }
        if (fmt == null) fmt = OutputFormat.YOLO_FLAT;
        if (k <= 0) k = 1;
        return new KeypointPostprocessor(fmt, k);
    }

    public OutputFormat getFormat() { return format; }
    public int getNumKeypoints() { return numKeypoints; }

    public List<float[]> postprocess(Object raw,
                                     int originalW, int originalH,
                                     int inputW, int inputH,
                                     boolean coordsNormalized) {
        float[][] coords;
        switch (format) {
            case YOLO_FLAT:
                coords = parseYoloFlat(raw, numKeypoints);
                break;
            case REGRESSION:
                coords = parseRegression(raw, numKeypoints, 2);
                break;
            case REGRESSION_3:
                coords = parseRegression(raw, numKeypoints, 3);
                break;
            case HEATMAP:
                coords = parseHeatmap(raw, inputW, inputH, numKeypoints);
                break;
            default:
                throw new IllegalArgumentException("未知格式: " + format);
        }

        List<float[]> result = new ArrayList<>(coords.length);
        // 由于推理图 = 原图 + 右侧/底部零值 padding，不做任何尺寸缩放，
        // 所以模型输出的 "输入图像素坐标" 就是 "原图像素坐标"（1:1 对应）。
        // 只有当输出是 0~1 的归一化坐标时，乘以输入图大小（inW/inH）。
        for (float[] p : coords) {
            float x = p[0];
            float y = p[1];
            if (coordsNormalized) {
                x = x * inputW;
                y = y * inputH;
            }
            result.add(new float[]{x, y});
        }
        return result;
    }

    // —— 下面是各种格式的解析 ——

    /**
     * 扁平化 YOLO 风格输出：每一行 [cx, cy, w, h, conf, cls, kp1x, kp1y, kp2x, kp2y, ...]
     * 只取末尾成对的 keypoint 坐标（忽略前 6 个标量）。
     * 如果有多行，取 conf（索引 4）最大的那一条。
     */
    private static float[][] parseYoloFlat(Object raw, int numKpts) {
        float[][] rows = to2D(raw);
        int cols = rows[0].length;

        int bestRow = 0;
        float bestConf = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < rows.length; i++) {
            float conf = rows[i].length > 4 ? rows[i][4] : 0f;
            if (conf > bestConf) { bestConf = conf; bestRow = i; }
        }
        float[] r = rows[bestRow];

        // keypoint 从索引 6 开始成对取
        int remaining = cols - 6;
        int pairs = remaining > 0 ? remaining / 2 : 0;
        if (pairs <= 0) {
            // 退化：如果列数 < 6，说明没有 bbox/conf，直接拿第 0、1 列当作 1 个 keypoint
            pairs = 1;
        }
        pairs = Math.min(pairs, numKpts);
        float[][] out = new float[pairs][2];
        for (int i = 0; i < pairs; i++) {
            out[i][0] = r[6 + 2 * i];
            out[i][1] = r[6 + 2 * i + 1];
        }
        return out;
    }

    private static float[][] parseRegression(Object raw, int numKpts, int colsPerRow) {
        float[][] rows = to2D(raw);
        int k = Math.min(numKpts, rows.length);
        float[][] out = new float[k][2];
        for (int i = 0; i < k; i++) {
            out[i][0] = rows[i][0];
            out[i][1] = rows[i][1];
        }
        return out;
    }

    private static float[][] parseHeatmap(Object raw, int inputW, int inputH, int numKpts) {
        float[][][] hm3;
        if (raw instanceof float[][][][]) hm3 = ((float[][][][]) raw)[0];
        else if (raw instanceof float[][][]) hm3 = (float[][][]) raw;
        else throw new RuntimeException("不支持的热图输出: " + raw.getClass());

        int k = Math.min(numKpts, hm3.length);
        int h = hm3[0].length;
        int w = hm3[0][0].length;
        float toX = (float) inputW / w;
        float toY = (float) inputH / h;

        float[][] out = new float[k][2];
        for (int i = 0; i < k; i++) {
            float maxV = Float.NEGATIVE_INFINITY;
            int mx = 0, my = 0;
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float v = hm3[i][y][x];
                    if (v > maxV) { maxV = v; mx = x; my = y; }
                }
            }
            out[i][0] = (mx + 0.5f) * toX;
            out[i][1] = (my + 0.5f) * toY;
        }
        return out;
    }

    /** 统一把原始 ONNX 输出拉成 float[行][列]。 */
    private static float[][] to2D(Object raw) {
        if (raw instanceof float[][]) return (float[][]) raw;
        if (raw instanceof float[][][]) {
            float[][][] a = (float[][][]) raw;
            // 第一维是 batch，取 batch=0
            return a[0];
        }
        if (raw instanceof float[][][][]) {
            float[][][][] a = (float[][][][]) raw;
            return a[0][0];
        }
        if (raw instanceof float[]) {
            // 一维，强行转成 1 行 N 列
            float[] r = (float[]) raw;
            return new float[][]{r};
        }
        throw new RuntimeException("不支持的输出类型: " + raw.getClass().getName());
    }
}
