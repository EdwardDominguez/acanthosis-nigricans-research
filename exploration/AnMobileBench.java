import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import java.io.BufferedReader;
import java.io.FileReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import java.util.Map;

public class AnMobileBench {
    private static final int SIDE = 224;
    private static final int PIXELS = SIDE * SIDE;
    private static final float[] MEAN = {.485f, .456f, .406f};
    private static final float[] STD = {.229f, .224f, .225f};

    private static float[] decode(byte[] jpeg) {
        Bitmap bitmap = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length);
        if (bitmap == null) throw new IllegalArgumentException("Invalid JPEG");
        Bitmap resized = Bitmap.createScaledBitmap(bitmap, SIDE, SIDE, true);
        int[] argb = new int[PIXELS];
        resized.getPixels(argb, 0, SIDE, 0, 0, SIDE, SIDE);
        if (resized != bitmap) resized.recycle();
        bitmap.recycle();
        float[] values = new float[3 * PIXELS];
        for (int i = 0; i < PIXELS; i++) {
            for (int c = 0; c < 3; c++) {
                int channel = (argb[i] >> (16 - 8 * c)) & 255;
                values[c * PIXELS + i] = (channel / 255f - MEAN[c]) / STD[c];
            }
        }
        return values;
    }

    private static float[] logits(OrtEnvironment env, OrtSession session, float[] values) throws Exception {
        try (OnnxTensor input = OnnxTensor.createTensor(env, FloatBuffer.wrap(values), new long[]{1,3,SIDE,SIDE});
             OrtSession.Result output = session.run(Collections.singletonMap("image", input))) {
            return ((float[][])output.get(0).getValue())[0];
        }
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private static long proc(String key) throws Exception {
        try (BufferedReader status = new BufferedReader(new FileReader("/proc/self/status"))) {
            for (String line = status.readLine(); line != null; line = status.readLine()) {
                if (line.startsWith(key + ":")) return Long.parseLong(line.trim().split("\\s+")[1]);
            }
        }
        throw new IllegalStateException("Missing process memory field " + key);
    }

    private static double msSince(long start) { return (System.nanoTime() - start) / 1e6; }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        String nativePath = args[0];
        System.setProperty("onnxruntime.native.path", nativePath);
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        int samples = args.length - 3;
        byte[][] jpegs = new byte[samples][];
        for (int i = 0; i < samples; i++) jpegs[i] = Files.readAllBytes(Paths.get(args[i + 3]));
        byte[] tensor = Files.readAllBytes(Paths.get(args[2]));
        float[] reference = new float[3 * PIXELS];
        ByteBuffer.wrap(tensor).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(reference);
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            long idle = proc("VmRSS");
            long start = System.nanoTime();
            try (OrtSession session = env.createSession(args[1], options)) {
                double init = msSince(start);
                start = System.nanoTime();
                int first = argmax(logits(env, session, decode(jpegs[0])));
                double cold = msSince(start);
                System.out.printf("startup,%.6f,%.6f,%d,%d,%d%n", init, cold, first, idle, proc("VmHWM"));
                System.out.println("reference_tensor_logits," + Arrays.toString(logits(env, session, reference)));
                System.out.println("jpeg_logits," + Arrays.toString(logits(env, session, decode(jpegs[0]))));
                for (int i = 0; i < 30; i++) argmax(logits(env, session, decode(jpegs[i % samples])));
                for (int i = 0; i < 200; i++) {
                    byte[] jpeg = jpegs[i % samples];
                    start = System.nanoTime();
                    int predicted = argmax(logits(env, session, decode(jpeg)));
                    double full = msSince(start);
                    float[] input = decode(jpeg);
                    start = System.nanoTime();
                    logits(env, session, input);
                    double pure = msSince(start);
                    System.out.printf("sample,%d,%.6f,%.6f,%d%n", i, full, pure, predicted);
                }
                System.out.printf("memory_kib,%d,%d%n", idle, proc("VmHWM"));
            }
        }
    }
}
