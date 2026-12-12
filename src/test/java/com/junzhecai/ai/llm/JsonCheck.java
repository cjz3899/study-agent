package com.junzhecai.ai.llm;

import java.util.List;
import java.util.Map;

/**
 * 零依赖 Json 编解码自检程序。
 */
public final class JsonCheck {

    public static void main(String[] args) {
        Map<String, Object> payload = Json.obj();
        payload.put("name", "小傅哥\"ToyAgent\"\n换行\t制表");
        payload.put("count", 42);
        payload.put("neg", -7);
        payload.put("ratio", 0.75);
        payload.put("wholeDouble", 12.0);
        payload.put("active", true);
        payload.put("deleted", false);
        payload.put("nothing", null);
        payload.put("emptyObj", Map.of());
        payload.put("emptyArr", List.of());
        payload.put("tags", List.of("java21", "agent", 2026));

        String encoded = Json.write(payload);
        Object decodedObj = Json.parse(encoded);
        if (!(decodedObj instanceof Map<?, ?> decoded)) {
            throw new AssertionError("解析结果应为 Map");
        }

        assertEquals(payload.get("name"), decoded.get("name"), "name");
        assertEquals(42L, decoded.get("count"), "count");
        assertEquals(-7L, decoded.get("neg"), "neg");
        assertEquals(0.75, decoded.get("ratio"), "ratio");
        assertEquals(12L, decoded.get("wholeDouble"), "wholeDouble");
        assertEquals(Boolean.TRUE, decoded.get("active"), "active");
        assertEquals(Boolean.FALSE, decoded.get("deleted"), "deleted");
        assertEquals(null, decoded.get("nothing"), "nothing");
        assertEquals(Map.of(), decoded.get("emptyObj"), "emptyObj");
        assertEquals(List.of(), decoded.get("emptyArr"), "emptyArr");

        // Unicode 转义解析检查
        Object unicodeParsed = Json.parse("{\"greet\":\"\\u4f60\\u597d\"}");
        assertEquals("你好", Json.str(unicodeParsed, "greet"), "unicode");

        System.out.println("JsonCheck PASSED -> " + encoded);
    }

    private static void assertEquals(Object expected, Object actual, String field) {
        if (expected == null ? actual != null : !expected.equals(actual)) {
            throw new AssertionError("字段 " + field + " 不匹配，期望=" + expected + "，实际=" + actual);
        }
    }
}
