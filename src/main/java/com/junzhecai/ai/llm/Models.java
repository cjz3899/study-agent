package com.junzhecai.ai.llm;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

public final class Models {

    private static String baseUrl;
    private static String apiKey;
    private static String modelName;
    private static String jevUrl;
    private static String jevApiKey;
    private static String jevModel;

    static {
        load();
    }

    private Models() {
    }

    private static void load() {
        Properties props = new Properties();
        Path conf = Path.of("config.properties");
        if (Files.exists(conf)) {
            try (InputStream in = Files.newInputStream(conf)) {
                props.load(in);
            } catch (IOException e) {
                System.err.println("[study-agent] 读取 config.properties 失败: " + e.getMessage());
            }
        }

        baseUrl = firstNonBlank(
                props.getProperty("base-url"),
                env("LLM_BASE_URL"),
                env("OPENAI_BASE_URL"),
                "https://api.deepseek.com/v1");
        apiKey = firstNonBlank(
                props.getProperty("api-key"),
                env("LLM_API_KEY"),
                env("OPENAI_API_KEY"),
                "");
        modelName = firstNonBlank(
                props.getProperty("model"),
                env("LLM_MODEL"),
                env("OPENAI_MODEL"),
                "deepseek-chat");
        jevUrl = firstNonBlank(props.getProperty("jev-url"), env("JEV_URL"), "");
        jevApiKey = firstNonBlank(props.getProperty("jev-api-key"), env("JEV_API_KEY"), "");
        jevModel = firstNonBlank(props.getProperty("jev-model"), env("JEV_MODEL"), "");
    }

    public static JevModel jevOrNull() {
        if (jevUrl.isBlank() || jevApiKey.isBlank() || jevModel.isBlank()) {
            return null;
        }
        try {
            URI endpoint = URI.create(jevUrl);
            if ("https".equalsIgnoreCase(endpoint.getScheme()) && endpoint.getHost() != null) {
                return new JevModel(jevUrl, jevApiKey, jevModel);
            }
        } catch (IllegalArgumentException e) {
            return null;
        }
        return null;
    }

    /**
     * 有真实 Key 则返回 OpenAiChatModel，否则返回 null。
     */
    public static OpenAiChatModel openAiOrNull() {
        if (!isRealModel()) {
            return null;
        }
        return new OpenAiChatModel(baseUrl, apiKey, modelName);
    }

    /**
     * 获取默认对话模型：有 Key 走真实接口，无 Key 自动回退 MockChatModel。
     */
    public static ChatModel defaultModel() {
        OpenAiChatModel real = openAiOrNull();
        if (real != null) {
            return real;
        }
        System.out.println("[study-agent] 未检测到 api-key（config.properties 或 LLM_API_KEY），当前使用 MockChatModel 离线演示。");
        return new MockChatModel();
    }

    public static boolean isRealModel() {
        return apiKey != null && !apiKey.isBlank();
    }

    public static String modelName() {
        return isRealModel() ? modelName : "mock-model";
    }

    private static String firstNonBlank(String... values) {
        for (int i = 0; i < values.length - 1; i++) {
            if (values[i] != null && !values[i].isBlank()) {
                return values[i].trim();
            }
        }
        return values[values.length - 1];
    }

    private static String env(String key) {
        String v = System.getenv(key);
        return (v == null || v.isBlank()) ? null : v;
    }
}
