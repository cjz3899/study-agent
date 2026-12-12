package com.junzhecai.ai.llm;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 零依赖轻量 JSON 工具（手写递归下降解析器 + 序列化器）。
 * <p>
 * 为了不引入 Jackson / Gson 等第三方库，本类用纯 JDK 完成模型 HTTP 协议所需的
 * JSON 编解码：
 * <ul>
 *   <li>{@link #parse(String)} 返回 {@code Map / List / String / Long / Double / Boolean / null}；</li>
 *   <li>{@link #write(Object)} 将上述结构序列化为标准 JSON 字符串。</li>
 * </ul>
 */
public final class Json {

    private Json() {
    }

    // ---------------------------------------------------------------- 编码

    /** 将 Java 对象（Map / List / 基本类型）编码为 JSON 字符串。 */
    public static String write(Object value) {
        StringBuilder sb = new StringBuilder();
        writeValue(value, sb);
        return sb.toString();
    }

    private static void writeValue(Object value, StringBuilder sb) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof String s) {
            writeString(s, sb);
        } else if (value instanceof Boolean || value instanceof Integer || value instanceof Long) {
            sb.append(value);
        } else if (value instanceof Double d) {
            if (d == Math.floor(d) && !Double.isInfinite(d) && !Double.isNaN(d)) {
                sb.append((long) (double) d);
            } else {
                sb.append(d);
            }
        } else if (value instanceof Number n) {
            sb.append(n);
        } else if (value instanceof Map<?, ?> map) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                if (!first) {
                    sb.append(',');
                }
                first = false;
                writeString(String.valueOf(entry.getKey()), sb);
                sb.append(':');
                writeValue(entry.getValue(), sb);
            }
            sb.append('}');
        } else if (value instanceof List<?> list) {
            sb.append('[');
            boolean first = true;
            for (Object item : list) {
                if (!first) {
                    sb.append(',');
                }
                first = false;
                writeValue(item, sb);
            }
            sb.append(']');
        } else {
            writeString(String.valueOf(value), sb);
        }
    }

    private static void writeString(String s, StringBuilder sb) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }

    // ---------------------------------------------------------------- 解析

    /** 将 JSON 文本解析为 Map / List / String / Number / Boolean / null。 */
    public static Object parse(String text) {
        if (text == null) {
            throw new IllegalArgumentException("JSON 输入不能为 null");
        }
        Parser parser = new Parser(text);
        Object value = parser.parseValue();
        parser.skipWs();
        if (parser.hasMore()) {
            throw parser.error("存在多余字符");
        }
        return value;
    }

    /** 便捷取值：从 Map 中按 key 取字符串，缺失或非 Map 时返回 null。 */
    public static String str(Object map, String key) {
        if (!(map instanceof Map<?, ?> m)) {
            return null;
        }
        Object v = m.get(key);
        return v == null ? null : String.valueOf(v);
    }

    /** 创建一个保持插入顺序的 JSON 对象容器。 */
    public static Map<String, Object> obj() {
        return new LinkedHashMap<>();
    }

    private static final class Parser {
        private final String text;
        private int pos;

        Parser(String text) {
            this.text = text;
        }

        Object parseValue() {
            skipWs();
            char c = peek();
            return switch (c) {
                case '{' -> parseObject();
                case '[' -> parseArray();
                case '"' -> parseString();
                case 't' -> expect("true", Boolean.TRUE);
                case 'f' -> expect("false", Boolean.FALSE);
                case 'n' -> expect("null", null);
                default -> parseNumber();
            };
        }

        private Map<String, Object> parseObject() {
            Map<String, Object> map = Json.obj();
            pos++; // consume '{'
            skipWs();
            if (peek() == '}') {
                pos++;
                return map;
            }
            while (true) {
                skipWs();
                String key = parseString();
                skipWs();
                if (peek() != ':') {
                    throw error("期望 ':'");
                }
                pos++;
                map.put(key, parseValue());
                skipWs();
                char c = peek();
                if (c == ',') {
                    pos++;
                } else if (c == '}') {
                    pos++;
                    return map;
                } else {
                    throw error("期望 ',' 或 '}'");
                }
            }
        }

        private List<Object> parseArray() {
            List<Object> list = new ArrayList<>();
            pos++; // consume '['
            skipWs();
            if (peek() == ']') {
                pos++;
                return list;
            }
            while (true) {
                list.add(parseValue());
                skipWs();
                char c = peek();
                if (c == ',') {
                    pos++;
                } else if (c == ']') {
                    pos++;
                    return list;
                } else {
                    throw error("期望 ',' 或 ']'");
                }
            }
        }

        private String parseString() {
            if (peek() != '"') {
                throw error("期望字符串起始双引号");
            }
            pos++;
            StringBuilder sb = new StringBuilder();
            while (true) {
                if (pos >= text.length()) {
                    throw error("字符串未闭合");
                }
                char c = text.charAt(pos++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c == '\\') {
                    if (pos >= text.length()) {
                        throw error("转义序列不完整");
                    }
                    char esc = text.charAt(pos++);
                    switch (esc) {
                        case '"' -> sb.append('"');
                        case '\\' -> sb.append('\\');
                        case '/' -> sb.append('/');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'u' -> {
                            if (pos + 4 > text.length()) {
                                throw error("Unicode 转义长度不足");
                            }
                            String hex = text.substring(pos, pos + 4);
                            pos += 4;
                            sb.append((char) Integer.parseInt(hex, 16));
                        }
                        default -> throw error("非法转义 \\" + esc);
                    }
                } else {
                    sb.append(c);
                }
            }
        }

        private Number parseNumber() {
            int start = pos;
            if (pos < text.length() && text.charAt(pos) == '-') {
                pos++;
            }
            while (pos < text.length() && "+-.eE0123456789".indexOf(text.charAt(pos)) >= 0) {
                pos++;
            }
            String num = text.substring(start, pos);
            if (num.isEmpty() || "-".equals(num)) {
                throw error("非法字符 '" + (pos < text.length() ? text.charAt(pos) : "EOF") + "'");
            }
            if (num.contains(".") || num.contains("e") || num.contains("E")) {
                return Double.parseDouble(num);
            }
            try {
                return Long.parseLong(num);
            } catch (NumberFormatException e) {
                return Double.parseDouble(num);
            }
        }

        private <T> T expect(String word, T result) {
            if (text.startsWith(word, pos)) {
                pos += word.length();
                return result;
            }
            throw error("期望 " + word);
        }

        void skipWs() {
            while (pos < text.length() && Character.isWhitespace(text.charAt(pos))) {
                pos++;
            }
        }

        boolean hasMore() {
            return pos < text.length();
        }

        private char peek() {
            if (pos >= text.length()) {
                throw error("意外到达输入末尾");
            }
            return text.charAt(pos);
        }

        IllegalArgumentException error(String msg) {
            return new IllegalArgumentException("JSON 解析失败@" + pos + ": " + msg);
        }
    }
}
