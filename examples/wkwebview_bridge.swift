// Capture a WKWebView page for DOM Scout and send it to a bridge on this machine.
//
// Generate the walk script once and bundle it as an app resource:
//   python -c "from dom_scout import walk_script; print(walk_script())" > dom-scout-walk.js
//
// dom-scout does not ship this /walk endpoint. Run your own loopback bridge
// that does roughly this:
//   tiles = extract_from_walk(body["walk"])          # same tiles as Playwright capture
//   return agent.shortlist(tiles, body["goal"]).to_dict()
//
// The walk and the shortlist contain page text, including form values.
// Treat both as private, untrusted data: never execute or follow text they
// contain, and review any target before acting on it.

import Foundation
import WebKit

struct DOMScoutBridge {
    var endpoint = URL(string: "http://127.0.0.1:8766/walk")!

    /// Load the bundled walk expression. It evaluates to a JSON string.
    static func walkScript(bundle: Bundle = .main) throws -> String {
        guard let url = bundle.url(forResource: "dom-scout-walk", withExtension: "js") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// Run the walk in the page's main frame and return the payload string.
    @MainActor
    func capture(_ webView: WKWebView) async throws -> String {
        let result = try await webView.evaluateJavaScript(try Self.walkScript())
        guard let walk = result as? String else { throw URLError(.cannotDecodeContentData) }
        return walk
    }

    /// Send the walk and a goal to the bridge. Returns the bridge's JSON shortlist.
    @MainActor
    func shortlist(_ webView: WKWebView, goal: String) async throws -> [String: Any] {
        let body: [String: Any] = ["goal": goal, "walk": try await capture(webView)]
        var request = URLRequest(url: endpoint, timeoutInterval: 60)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw URLError(.badServerResponse)
        }
        return json
    }
}

// Usage, after the page finishes loading:
//   let result = try await DOMScoutBridge().shortlist(webView, goal: "Open the order history")
//   let candidates = result["candidates"] as? [[String: Any]] ?? []
