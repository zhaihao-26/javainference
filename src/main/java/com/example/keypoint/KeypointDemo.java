package com.example.keypoint;

import ai.onnxruntime.OrtException;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Ellipse2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;

/**
 * 主入口：<model.onnx> <image.jpg> [--format=...] [--num=...] [--normalized=...] [--gpu]
 *
 * 为了避免模型内部下采样/上采样出现"差1像素"导致的 Concat 维度不匹配，
 * 推理用对齐到 32 的整数倍（也是大多数关键点检测模型的常见要求）。
 * 关键点坐标最后会映射回原图坐标。
 */
public class KeypointDemo {

    private static final int ALIGN = 32;   // 必须是 32 的倍数，否则模型内部 concat 维度不匹配会崩

    public static void main(String[] args) throws OrtException, IOException {
        if (args.length < 2) {
            System.err.println("用法: KeypointDemo <模型路径> <图片路径> [--format=REGRESSION|HEATMAP] [--num=K] [--normalized=true|false] [--gpu]");
            System.exit(1);
        }

        String modelPath = args[0];
        String imagePath = args[1];

        KeypointPostprocessor.OutputFormat fmt = null;
        int numKpts = 0;
        boolean normalized = false;   // 模型输出坐标是否是 0~1
        boolean useGpu = false;
        int align = ALIGN;

        for (int i = 2; i < args.length; i++) {
            String a = args[i];
            if (a.startsWith("--format=") && !"AUTO".equalsIgnoreCase(a.substring("--format=".length()))) {
                fmt = KeypointPostprocessor.OutputFormat.valueOf(a.substring("--format=".length()).toUpperCase());
            } else if (a.startsWith("--num=")) {
                numKpts = Integer.parseInt(a.substring("--num=".length()));
            } else if (a.startsWith("--normalized=")) {
                normalized = Boolean.parseBoolean(a.substring("--normalized=".length()));
            } else if (a.equals("--gpu")) {
                useGpu = true;
            } else if (a.startsWith("--align=")) {
                align = Integer.parseInt(a.substring("--align=".length()));
            } else {
                System.err.println("忽略未知参数: " + a);
            }
        }

        // 1) 读图片
        File imgFile = new File(imagePath);
        if (!imgFile.isFile()) throw new IOException("找不到图片: " + imgFile.getAbsolutePath());
        BufferedImage original = ImageIO.read(imgFile);
        if (original == null) throw new IOException("无法读取图片: " + imgFile.getAbsolutePath());
        int origW = original.getWidth();
        int origH = original.getHeight();
        System.out.println("图片: " + imagePath + " (" + origW + "x" + origH + ")");

        // 2) 推理尺寸：对齐到 ALIGN 倍数（避免模型内部 Concat 维度不匹配）。
        //    不做 resize，只在右侧/底部补零像素（letterbox padding），
        //    这样原图坐标 1:1 保留，后处理里不再需要换算。
        int inW = origW;
        int inH = origH;
        if (align > 0) {
            inW = ((origW + align - 1) / align) * align;
            inH = ((origH + align - 1) / align) * align;
        }
        if (inW != origW || inH != origH) {
            System.out.println("为对齐到 " + align + "，padding 到 " + inW + "x" + inH
                    + "（原图 " + origW + "x" + origH + "，右侧补 " + (inW - origW)
                    + " 列，底部补 " + (inH - origH) + " 行，零值像素）");
        }

        // 3) 加载模型 + 推理
        File modelFile = new File(modelPath);
        if (!modelFile.isFile()) throw new IOException("找不到模型: " + modelFile.getAbsolutePath());
        System.out.println("模型: " + modelPath);
        try (KeypointInferenceEngine engine = new KeypointInferenceEngine(modelPath, useGpu)) {
            engine.printIOInfo();

            float[] chw = toNCHWFloat(original, inW, inH);
            System.out.println("喂给模型的 tensor shape: [3, " + inH + ", " + inW + "]  ("
                    + (3 * inH * inW) + " 个 float)");
            long t0 = System.nanoTime();
            Object rawOutput = engine.infer(chw, inH, inW);
            long t1 = System.nanoTime();
            System.out.println("推理耗时: " + (t1 - t0) / 1_000_000 + " ms");

            // 4) 把模型原始输出完整打印出来（诊断用，不做任何截断/解析）
            long[] outShape = engine.getOutputShapeNoBatch();
            System.out.println();
            System.out.println("============ 模型原始输出 ============");
            System.out.println("完整 shape (去掉 batch): " + Arrays.toString(outShape));
            printRawOutput(rawOutput);
            System.out.println("======================================");

            KeypointPostprocessor post = KeypointPostprocessor.autoDetect(outShape, fmt, numKpts);
            System.out.println("后处理: format=" + post.getFormat()
                    + ", numKeypoints=" + post.getNumKeypoints()
                    + ", normalized=" + normalized);

            List<float[]> kpts = post.postprocess(rawOutput, origW, origH, inW, inH, normalized);

            System.out.println();
            System.out.println("==== 关键点（原图坐标, 像素）====");
            for (int i = 0; i < kpts.size(); i++) {
                float[] p = kpts.get(i);
                System.out.printf("  kpt[%02d] = (%.2f, %.2f)%n", i, p[0], p[1]);
            }

            // 5) 在原图上把 keypoint 画出来（红圈 + 数字），保存为 <原文件名>_kpt.jpg
            String outPath = drawKeypointsOnImage(imagePath, original, kpts);
            System.out.println();
            System.out.println("已保存标注图: " + outPath);
        }
    }

    /**
     * BufferedImage → [3, inH, inW] float，直接取原始像素。
     * - 3 个通道分别写入 3 个 plane（plane 0/1/2）
     * - 像素保持 0~255，不做任何归一化 / 缩放
     * - 原图放在左上角 (0,0)-(origW,origH)，右侧/底部 padding 区域保持零值
     */
    private static float[] toNCHWFloat(BufferedImage img, int inW, int inH) {
        int origW = img.getWidth();
        int origH = img.getHeight();
        float[] chw = new float[3 * inH * inW];
        int plane = inH * inW;
        for (int y = 0; y < origH; y++) {
            for (int x = 0; x < origW; x++) {
                int rgb = img.getRGB(x, y);
                int idx = y * inW + x;
                chw[idx]               = rgb & 0xFF;
                chw[plane + idx]       = (rgb >> 8) & 0xFF;
                chw[2 * plane + idx]   = (rgb >> 16) & 0xFF;
            }
        }
        return chw;
    }

    /**
     * 把 ONNX Runtime 返回的原始 float 数组完整打印（不做任何截断/解析）。
     * 支持 float[] / float[][] / float[][][] / float[][][][] 四种常见结构。
     * 对 2D（比如 [N, 8]），按行打印 "row[i] = [v0, v1, ...]"，方便对照 Python 的 numpy 输出。
     */
    private static void printRawOutput(Object raw) {
        if (raw == null) {
            System.out.println("原始输出: null");
            return;
        }
        System.out.println("原始输出 Java 类型: " + raw.getClass().getName());

        if (raw instanceof float[]) {
            float[] a = (float[]) raw;
            System.out.println("shape: [" + a.length + "] (1 行, " + a.length + " 列)");
            StringBuilder sb = new StringBuilder("  row[0] = [");
            for (int j = 0; j < a.length; j++) {
                if (j > 0) sb.append(", ");
                sb.append(String.format("%.4f", a[j]));
            }
            sb.append("]");
            System.out.println(sb);
            return;
        }

        if (raw instanceof float[][]) {
            float[][] a = (float[][]) raw;
            System.out.println("shape: [" + a.length + ", " + (a.length > 0 ? a[0].length : 0) + "]");
            for (int i = 0; i < a.length; i++) {
                StringBuilder sb = new StringBuilder("  row[").append(i).append("] = [");
                for (int j = 0; j < a[i].length; j++) {
                    if (j > 0) sb.append(", ");
                    sb.append(String.format("%.4f", a[i][j]));
                }
                sb.append("]");
                System.out.println(sb);
            }
            return;
        }

        // 更高维：扁平化打印前若干值（避免刷屏），但把 shape 打印清楚
        float[] flat = flatten(raw);
        int[] shape = guessShape(raw);
        StringBuilder shapeSb = new StringBuilder("[");
        for (int i = 0; i < shape.length; i++) {
            if (i > 0) shapeSb.append(", ");
            shapeSb.append(shape[i]);
        }
        shapeSb.append("]");
        System.out.println("shape: " + shapeSb + " (扁平化共 " + flat.length + " 个元素)");

        int limit = Math.min(flat.length, 512);
        StringBuilder sb = new StringBuilder("  flat[0..").append(limit - 1).append("] = [");
        for (int j = 0; j < limit; j++) {
            if (j > 0) sb.append(", ");
            sb.append(String.format("%.4f", flat[j]));
        }
        if (flat.length > limit) sb.append(", ...");
        sb.append("]");
        System.out.println(sb);
    }

    /** 推断原始输出的维度（仅用于打印；推断不准时也无妨）。 */
    private static int[] guessShape(Object raw) {
        if (raw instanceof float[]) return new int[]{((float[]) raw).length};
        if (raw instanceof float[][]) {
            float[][] a = (float[][]) raw;
            return new int[]{a.length, a.length > 0 ? a[0].length : 0};
        }
        if (raw instanceof float[][][]) {
            float[][][] a = (float[][][]) raw;
            int d1 = a.length;
            int d2 = d1 > 0 ? a[0].length : 0;
            int d3 = (d1 > 0 && d2 > 0) ? a[0][0].length : 0;
            return new int[]{d1, d2, d3};
        }
        if (raw instanceof float[][][][]) {
            float[][][][] a = (float[][][][]) raw;
            int d1 = a.length;
            int d2 = d1 > 0 ? a[0].length : 0;
            int d3 = (d1 > 0 && d2 > 0) ? a[0][0].length : 0;
            int d4 = (d1 > 0 && d2 > 0 && d3 > 0) ? a[0][0][0].length : 0;
            return new int[]{d1, d2, d3, d4};
        }
        return new int[]{0};
    }

    private static float[] flatten(Object raw) {
        if (raw instanceof float[]) return (float[]) raw;
        if (raw instanceof float[][]) {
            float[][] a = (float[][]) raw;
            int total = 0;
            for (float[] r : a) total += r.length;
            float[] out = new float[total];
            int p = 0;
            for (float[] r : a) {
                System.arraycopy(r, 0, out, p, r.length);
                p += r.length;
            }
            return out;
        }
        if (raw instanceof float[][][]) {
            float[][][] a = (float[][][]) raw;
            java.util.List<Float> list = new java.util.ArrayList<>();
            for (float[][] r : a) for (float[] rr : r) for (float v : rr) list.add(v);
            float[] out = new float[list.size()];
            for (int i = 0; i < out.length; i++) out[i] = list.get(i);
            return out;
        }
        if (raw instanceof float[][][][]) {
            float[][][][] a = (float[][][][]) raw;
            java.util.List<Float> list = new java.util.ArrayList<>();
            for (float[][][] r : a) for (float[][] rr : r) for (float[] rrr : rr) for (float v : rrr) list.add(v);
            float[] out = new float[list.size()];
            for (int i = 0; i < out.length; i++) out[i] = list.get(i);
            return out;
        }
        return new float[0];
    }

    /**
     * 在原图上画出 keypoints（红色实心圆 + 细白边 + 序号），保存到一个新文件。
     * 新文件路径: <imagePath 去掉扩展名>_kpt.jpg（与原文件同目录）。
     * 返回保存的绝对路径。
     */
    private static String drawKeypointsOnImage(String imagePath, BufferedImage original, List<float[]> kpts) throws IOException {
        // 在原图像副本上画，避免破坏 original
        BufferedImage canvas = new BufferedImage(original.getWidth(), original.getHeight(), BufferedImage.TYPE_INT_RGB);
        Graphics2D g = canvas.createGraphics();
        g.drawImage(original, 0, 0, null);

        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);

        int maxSide = Math.max(original.getWidth(), original.getHeight());
        int radius = Math.max(4, maxSide / 200);     // 关键点圆圈半径，相对图像大小
        int stroke = Math.max(2, radius / 2);
        int fontSize = Math.max(10, maxSide / 60);
        g.setFont(new Font("SansSerif", Font.BOLD, fontSize));

        for (int i = 0; i < kpts.size(); i++) {
            float[] p = kpts.get(i);
            // 安全边界：如果坐标落在图像之外（padding 区域里的假阳性）就跳过
            if (Float.isNaN(p[0]) || Float.isNaN(p[1])) continue;
            int x = Math.round(p[0]);
            int y = Math.round(p[1]);
            if (x < 0 || y < 0 || x >= original.getWidth() || y >= original.getHeight()) continue;

            // 白色外圈
            g.setColor(Color.WHITE);
            g.fill(new Ellipse2D.Float(x - radius - stroke, y - radius - stroke,
                    2 * (radius + stroke), 2 * (radius + stroke)));
            // 红色内圆
            g.setColor(new Color(255, 60, 60));
            g.fill(new Ellipse2D.Float(x - radius, y - radius, 2 * radius, 2 * radius));

            // 序号（红色数字 + 白色描边）
            String label = String.valueOf(i);
            int lx = x + radius + stroke;
            int ly = y + fontSize / 3;
            g.setColor(Color.WHITE);
            // 用 4 方向描边让文字清晰
            g.drawString(label, lx - 1, ly);
            g.drawString(label, lx + 1, ly);
            g.drawString(label, lx, ly - 1);
            g.drawString(label, lx, ly + 1);
            g.setColor(new Color(255, 60, 60));
            g.drawString(label, lx, ly);
        }

        g.dispose();

        // 生成输出路径: 同目录，<原名>_kpt.jpg
        File src = new File(imagePath);
        String name = src.getName();
        int dot = name.lastIndexOf('.');
        String base = dot > 0 ? name.substring(0, dot) : name;
        File outFile = new File(src.getParentFile(), base + "_kpt.jpg");
        ImageIO.write(canvas, "jpg", outFile);
        return outFile.getAbsolutePath();
    }
}
