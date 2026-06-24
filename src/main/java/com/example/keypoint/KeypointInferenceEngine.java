package com.example.keypoint;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.util.Collections;
import java.util.Arrays;
import java.util.Map;

/**
 * ONNX 推理引擎。
 * <p>
 * 用法：<pre>
 *   KeypointInferenceEngine engine = new KeypointInferenceEngine("model.onnx", false);
 *   Object out = engine.infer(chwData, height, width);   // chwData = [1,3,H,W]
 *   engine.close();
 * </pre>
 */
public class KeypointInferenceEngine implements AutoCloseable {

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final String outputName;
    private final long[] inputShape;        // 从模型元数据读取的输入 shape（包含动态维度 -1）
    private final long[] outputShape;
    private final int inputRank;            // 输入的维度数（3 或 4）

    public KeypointInferenceEngine(String modelPath, boolean useGpu) throws OrtException {
        this.env = OrtEnvironment.getEnvironment();

        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        if (useGpu) opts.addCUDA(0);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        this.session = env.createSession(modelPath, opts);

        Map.Entry<String, NodeInfo> inEntry = session.getInputInfo().entrySet().iterator().next();
        this.inputName = inEntry.getKey();
        this.inputShape = ((TensorInfo) inEntry.getValue().getInfo()).getShape();
        this.inputRank = inputShape.length;

        Map.Entry<String, NodeInfo> outEntry = session.getOutputInfo().entrySet().iterator().next();
        this.outputName = outEntry.getKey();
        this.outputShape = ((TensorInfo) outEntry.getValue().getInfo()).getShape();
    }

    /** 输入张量的实际 shape（把动态维度用 height/width 填进去）。 */
    private long[] buildInputShape(int height, int width) {
        //   rank==3 -> [3, H, W]
        //   rank==4 -> [1, 3, H, W]
        // 最后两维：倒数第二 = H(height)，最末 = W(width)
        if (inputRank == 3) {
            return new long[]{3, height, width};
        }
        long[] shape = new long[inputRank];
        for (int i = 0; i < inputRank; i++) shape[i] = inputShape[i];
        for (int i = 0; i < inputRank; i++) {
            if (shape[i] == -1) {
                if (i == inputRank - 1) shape[i] = width;
                else if (i == inputRank - 2) shape[i] = height;
                else shape[i] = 1;
            }
        }
        return shape;
    }

    public Object infer(float[] chwData, int height, int width) throws OrtException {
        long[] shape = buildInputShape(height, width);
        try (OnnxTensor tensor = OnnxTensor.createTensor(env,
                java.nio.FloatBuffer.wrap(chwData), shape);
             OrtSession.Result result = session.run(Collections.singletonMap(inputName, tensor))) {
            return result.get(0).getValue();
        }
    }

    /** 去掉 batch 维度后的输出 shape，供后处理自动探测用。 */
    public long[] getOutputShapeNoBatch() {
        if (outputShape.length <= 1) return outputShape;
        long[] rest = new long[outputShape.length - 1];
        System.arraycopy(outputShape, 1, rest, 0, rest.length);
        return rest;
    }

    public void printIOInfo() {
        try {
            System.out.println("=== ONNX 输入信息 ===");
            for (Map.Entry<String, NodeInfo> e : session.getInputInfo().entrySet()) {
                System.out.println("  " + e.getKey() + " -> " + e.getValue());
            }
            System.out.println("  实际使用的 input shape: " + Arrays.toString(inputShape)
                    + " (rank=" + inputRank + ")");
            System.out.println("=== ONNX 输出信息 ===");
            for (Map.Entry<String, NodeInfo> e : session.getOutputInfo().entrySet()) {
                System.out.println("  " + e.getKey() + " -> " + e.getValue());
            }
        } catch (OrtException ex) {
            ex.printStackTrace();
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
