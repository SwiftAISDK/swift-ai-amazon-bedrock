import Foundation
import Testing
import SwiftAIProvider
import SwiftAITransport
@testable import SwiftAIAmazonBedrock

@Suite struct Weekly20261114FableTests {
    @Test(arguments: ["us.anthropic.claude-opus-5-6", "anthropic.claude-sonnet-5-6"])
    func bedrockClaude56UsesAdaptiveThinkingAndPrefixRecovery(_ modelID: String) async throws {
        let transport = RecordingTransport(response: jsonResponse(#"{"output":{"message":{"content":[{"text":"Done"}]}},"stopReason":"end_turn","usage":{"inputTokens":1,"outputTokens":2,"totalTokens":3}}"#))
        let provider = try AmazonBedrockProvider(settings: .init(region: "us-east-1", apiKey: "key", transport: transport))
        let model = try provider.languageModel(modelID)
        let result = try await model.generate(.init(messages: [.user("Hello")], providerOptions: [
            "amazonBedrock": ["reasoningConfig": ["type": "enabled", "budgetTokens": 2048], "anthropicBeta": ["other-beta"]]
        ]))
        let body = try decodeJSONBody(#require(await transport.requests().first?.body))
        #expect(body["additionalModelRequestFields"] == [
            "thinking": ["type": "adaptive", "block_binding": ["prefix_mismatch_behavior": "drop_block"]],
            "anthropic_beta": ["other-beta", "thinking-binding-controls-2026-08-01"]
        ])
        #expect(result.warnings.contains { $0.feature == "providerOptions.amazonBedrock.reasoningConfig" })
        #expect(bedrockSupportsStrictToolSpec(modelID: modelID))
        #expect(bedrockSupportsNativeStructuredOutput(modelID: modelID))
    }

    @Test(arguments: ["schema_enforcement_failed", "tool_use"])
    func bedrockClaude56DefersStrictCallsUntilStop(_ stop: String) async throws {
        let events: [JSONValue] = [
            ["messageStart": ["role": "assistant"]],
            ["contentBlockStart": ["contentBlockIndex": 0, "start": ["toolUse": ["toolUseId": "call", "name": "lookup"]]]],
            ["contentBlockDelta": ["contentBlockIndex": 0, "delta": ["toolUse": ["input": "{}"]]]],
            ["contentBlockStop": ["contentBlockIndex": 0]],
            ["messageStop": ["stopReason": .string(stop)]],
            ["metadata": ["usage": ["inputTokens": 1, "outputTokens": 2, "totalTokens": 3]]]
        ]
        let wire = try events.map { "data: " + String(decoding: try encodeJSONBody($0), as: UTF8.self) }.joined(separator: "\n\n")
        let transport = RecordingTransport(response: sseResponse(wire))
        let provider = try AmazonBedrockProvider(settings: .init(region: "us-east-1", apiKey: "key", transport: transport))
        let model = try provider.languageModel("us.anthropic.claude-sonnet-5-6")
        let request = LanguageModelRequest(messages: [.user("Hello")], tools: [
            "lookup": ["type": "object", "properties": [:], "additionalProperties": false, "strict": true]
        ])
        var parts: [LanguageStreamPart] = []
        for try await part in model.stream(request) { parts.append(part) }
        let calls = parts.compactMap { part -> AIToolCall? in
            if case let .toolCall(call) = part { return call }
            return nil
        }
        #expect(calls.count == (stop == "tool_use" ? 1 : 0))
        guard case let .finishMetadata(reason, _, _) = parts.last else { Issue.record("Missing finish"); return }
        #expect(reason == (stop == "tool_use" ? "tool-calls" : "error"))
        let body = try decodeJSONBody(#require(await transport.requests().first?.body))
        #expect(body["toolConfig"]?["tools"]?[0]?["toolSpec"]?["strict"] == true)
    }

    @Test func bedrockConverseRetainsToolResultsBeforeTextAttachment() throws {
        let ids = ["tooluse_A", "tooluse_B"]
        let prompt: [AIMessage] = [
            .init(role: .assistant, content: ids.map { .toolCall(.init(id: $0, name: "lookup", arguments: "{}")) }),
            .init(role: .tool, content: ids.map { .toolResult(.init(toolCallID: $0, toolName: "lookup", result: ["type": "json", "value": ["ok": true]])) }),
            .init(role: .user, content: [.text("Add a quote step"), .file(mimeType: "text/plain", data: Data("Quote".utf8), filename: "template.html")])
        ]
        let result = try bedrockConvertMessages(prompt, modelID: "anthropic.claude-sonnet-5-6")
        #expect(result.messages.count == 2)
        let content = try #require(result.messages[1]["content"]?.arrayValue)
        #expect(content.count == 4)
        #expect(content[0]["toolResult"]?["toolUseId"] == "tooluse_A")
        #expect(content[1]["toolResult"]?["toolUseId"] == "tooluse_B")
        #expect(content[2] == ["text": "Add a quote step"])
        #expect(content[3]["document"]?["source"] == ["bytes": .string(Data("Quote".utf8).base64EncodedString())])
    }

    @Test func bedrockConverseWarnsOnRemovedAssistantCustomContent() throws {
        let result = try bedrockConvertMessages([
            .system("You are a helpful assistant."),
            .init(role: .assistant, content: [.custom(["kind": "openai.compaction"], providerMetadata: [
                "openai": ["itemId": "cmp_1", "encryptedContent": "opaque"]
            ])]),
            .user("Continue")
        ], modelID: "anthropic.claude-sonnet-5-6")
        #expect(result.system == [["text": "You are a helpful assistant."]])
        #expect(result.messages == [["role": "user", "content": [["text": "Continue"]]]])
        #expect(result.warnings == [AIWarning(type: "unsupported", feature: "custom content part 'openai.compaction'",
            message: "Amazon Bedrock cannot replay custom content of kind 'openai.compaction'. It was removed from the assistant message.")])
    }

    @Test(arguments: ["inline text", "base64 data", "binary data"])
    func bedrockCitedTextDocumentPreservesUTF8(_ encoding: String) throws {
        let text = "Größe: 30"
        let bytes = Data(text.utf8)
        let data = encoding == "base64 data" ? try #require(Data(base64Encoded: bytes.base64EncodedString())) : bytes
        let result = try bedrockConvertMessages([.init(role: .user, content: [
            .file(mimeType: "text/plain", data: data, filename: "policy.txt", providerMetadata: ["bedrock": ["citations": ["enabled": true]]])
        ])], modelID: "anthropic.claude-sonnet-5-6")
        #expect(result.messages[0]["content"]?[0]?["document"] == [
            "format": "txt", "name": "policy", "source": ["text": .string(text)], "citations": ["enabled": true]
        ])
    }

    @Test func bedrockDocumentSourceUsesTextOnlyWithCitations() throws {
        let bytes = Data("policy".utf8)
        let prompt = [AIMessage(role: .user, content: [.file(mimeType: "text/plain", data: bytes, filename: "policy.txt")])]
        let plain = try bedrockConvertMessages(prompt, modelID: "anthropic.claude-sonnet-5-6")
        #expect(plain.messages[0]["content"]?[0]?["document"] == [
            "format": "txt", "name": "policy", "source": ["bytes": .string(bytes.base64EncodedString())]
        ])
        let result = AIToolResult(toolCallID: "call", toolName: "lookup", result: ["type": "content", "value": [
            ["type": "file", "mediaType": "text/plain", "filename": "policy.txt",
             "data": ["type": "data", "data": .string(bytes.base64EncodedString())],
             "providerOptions": ["bedrock": ["citations": ["enabled": true]]]]
        ]])
        let tool = try bedrockConvertMessages([.toolResult(result)], modelID: "anthropic.claude-sonnet-5-6")
        #expect(tool.messages[0]["content"]?[0]?["toolResult"]?["content"]?[0]?["document"] == [
            "format": "txt", "name": "policy", "source": ["text": "policy"], "citations": ["enabled": true]
        ])
    }

    @Test(arguments: ["anthropic.claude-fable-5-2", "us.anthropic.claude-fable-5-2", "global.anthropic.claude-fable-5-2"]) func fableFiveTwoKeepsBedrockStrictAndNativeOutputDisabled(modelID: String) {
        let prepared = bedrockPrepareTools(from: ["testFunction": ["type": "object", "properties": [:], "strict": true]], toolChoice: nil, modelID: modelID)
        #expect(prepared.toolConfig?["tools"]?[0]?["toolSpec"]?["strict"] == nil)
        #expect(prepared.warnings.contains { $0.feature == "strict" && $0.message?.contains("strict mode is not supported") == true })
        #expect(!bedrockSupportsStrictToolSpec(modelID: modelID))
        #expect(!bedrockSupportsNativeStructuredOutput(modelID: modelID))
        #expect(bedrockSupportsStrictToolSpec(modelID: "us.anthropic.claude-sonnet-5-5"))
        #expect(bedrockSupportsNativeStructuredOutput(modelID: "us.anthropic.claude-sonnet-5-5"))
    }

    @Test(arguments: ["anthropic.claude-fable-5", "anthropic.claude-fable-5-20260601-v1:0", "us.anthropic.claude-fable-5-20260601-v1:0"])
    func baseFableInvokeModelKeepsJSONToolFallbackIncludingDatedAliases(modelID: String) async throws {
        let transport = RecordingTransport(response: jsonResponse(#"{"content":[{"type":"tool_use","id":"json-1","name":"json","input":{"answer":"fable"}}],"stop_reason":"tool_use","usage":{"input_tokens":3,"output_tokens":2}}"#))
        let provider = try AmazonBedrockAnthropicProvider(settings: .init(region: "us-east-1", apiKey: "key", transport: transport))
        let model = try provider.messages(modelID)
        let schema: JSONValue = ["type": "object", "properties": ["answer": ["type": "string"]], "required": ["answer"], "additionalProperties": false]
        let result = try await model.generate(.init(messages: [.user("Return JSON")], responseFormat: .json(schema: schema), tools: ["weather": ["type": "object", "strict": true, "properties": ["city": ["type": "string"]]]]))
        let request = try #require(await transport.requests().first)
        let body = try decodeJSONBody(#require(request.body))
        #expect(request.url.path.hasSuffix("/invoke"))
        #expect(body["output_config"]?["format"] == nil)
        let tools = try #require(body["tools"]?.arrayValue)
        #expect(tools.contains { $0["name"] == "json" })
        #expect(tools.first { $0["name"] == "weather" }?["strict"] == nil)
        #expect(body["tool_choice"]?["type"] == "any")
        #expect(try decodeJSONBody(Data(result.text.utf8))["answer"] == "fable")
        #expect(result.warnings.contains { $0.feature == "strict" })
    }

    @Test(arguments: ["anthropic.claude-fable-5-1", "anthropic.claude-fable-5-2", "us.anthropic.claude-fable-5-1-20261101-v1:0", "us.anthropic.claude-fable-5-2-20261110-v1:0"])
    func genuineMinorAliasesRetainNativeFallbackForRejectedForcedTools(modelID: String) async throws {
        let transport = RecordingTransport(response: jsonResponse(#"{"content":[{"type":"text","text":"{\"answer\":\"native\"}"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}"#))
        let provider = try AmazonBedrockAnthropicProvider(settings: .init(region: "us-east-1", apiKey: "key", transport: transport))
        let schema: JSONValue = ["type": "object", "properties": ["answer": ["type": "string"]], "required": ["answer"], "additionalProperties": false]
        let result = try await provider.messages(modelID).generate(.init(messages: [.user("Return JSON")], responseFormat: .json(schema: schema), providerOptions: ["anthropic": ["structuredOutputMode": "jsonTool"]]))
        let body = try decodeJSONBody(#require(await transport.requests().first?.body))
        #expect(body["output_config"]?["format"]?["type"] == "json_schema")
        #expect(body["tools"] == nil)
        #expect(body["tool_choice"] == nil)
        #expect(try decodeJSONBody(Data(result.text.utf8))["answer"] == "native")
    }
}
