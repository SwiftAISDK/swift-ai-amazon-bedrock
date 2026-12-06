import Testing
import SwiftAIProvider
import SwiftAITransport
@testable import SwiftAIAmazonBedrock

// amazon-bedrock-chat-language-model.test.ts, Ergo inference profiles and reasoning.
@Suite struct BedrockErgoUpstreamTests {
    @Test(arguments: ["us.amazon.ergo-1.0", "global.amazon.ergo-1.0",
                      "arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0"])
    func mapsProfileReasoningAndRemovesUnsupportedSampling(_ modelID: String) async throws {
        let (reasoning, _) = try await generate(modelID, request: .init(messages: [.user("Hello")], providerOptions: [
            "amazonBedrock": ["reasoningConfig": ["maxReasoningEffort": "xhigh"]]
        ]))
        #expect(reasoning["additionalModelRequestFields"] == ["reasoning": ["effort": "xhigh"]])

        let (body, warnings) = try await generate(modelID, request: .init(
            messages: [.user("Hello")], temperature: 0.5, topP: 0.5, maxOutputTokens: 8192, stopSequences: ["END"]
        ))
        #expect(body["inferenceConfig"] == ["maxTokens": 8192])
        let fields: [String] = ["temperature", "topP", "stopSequences"]
        #expect(warnings == fields.map { field in
            AIWarning(type: "unsupported", feature: field, message: "\(field) is not supported by this model on the Converse API")
        })
    }

    @Test(arguments: ["low", "medium", "high", "xhigh", "max", "none", "minimal"])
    func mapsPortableReasoningEfforts(_ effort: String) async throws {
        let (body, warnings) = try await generate("global.amazon.ergo-1.0", request: .init(
            messages: [.user("Hello")], reasoning: effort
        ))
        let expected = ["none", "minimal"].contains(effort) ? "low" : effort
        #expect(body["additionalModelRequestFields"] == ["reasoning": ["effort": .string(expected)]])
        if expected == effort { #expect(warnings.isEmpty) }
        else { #expect(warnings.map(\.type) == ["compatibility"]) }
    }

    @Test func preservesRequestedSummaryAndOmitsUnspecifiedReasoning() async throws {
        let modelID = "global.amazon.ergo-1.0"
        let (request, warnings) = try await generate(modelID, request: .init(
            messages: [.user("Hello")], reasoning: "high", providerOptions: [
                "amazonBedrock": ["additionalModelRequestFields": ["reasoning": ["summary": "auto"]]]
            ]
        ))
        #expect(request["additionalModelRequestFields"] == ["reasoning": ["summary": "auto", "effort": "high"]])
        #expect(warnings.isEmpty)
        let (unspecified, defaultWarnings) = try await generate(modelID, request: .init(messages: [.user("Hello")]))
        #expect(unspecified["additionalModelRequestFields"] == nil)
        #expect(defaultWarnings.isEmpty)
    }

    private func generate(_ modelID: String, request: LanguageModelRequest) async throws -> (JSONValue, [AIWarning]) {
        let transport = RecordingTransport(response: jsonResponse(
            #"{"output":{"message":{"content":[{"text":"Hello"}],"role":"assistant"}},"stopReason":"end_turn","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2}}"#
        ))
        let provider = try AIProviders.amazonBedrock(configuration: .init(
            region: "us-east-1", accessKeyID: "AKIDEXAMPLE", secretAccessKey: "secret", transport: transport
        ))
        let result = try await provider.languageModel(modelID).generate(request)
        let sent = try #require(await transport.requests().first)
        return (try decodeJSONBody(try #require(sent.body)), result.warnings)
    }
}
