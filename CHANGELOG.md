# Changelog

## 1.4.0

- Keep later system messages on supported Anthropic Invoke models while retaining existing Converse reasoning and Mantle endpoint behavior. Reviewed npm @ai-sdk/amazon-bedrock 5.0.146 to 5.0.150. Offline validation passed with 56 owning packages, 3839 reported owning tests, 1761 compatibility tests and 55 tooling tests. The source audit records matching-release changes and retained coverage gaps. Paid provider calls were skipped.
  Compatibility: Converse and Mantle keep existing routing and public selectors. Invoke exposes the new shared option. The dependency minimum guarantees that the option is available in standalone installations.
