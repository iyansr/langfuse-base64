import { LanguageModel } from "@effect/ai";
import { OpenAiClient, OpenAiLanguageModel } from "@effect/ai-openai";
import { NodeSdk, Tracer } from "@effect/opentelemetry";
import { NodeHttpClient } from "@effect/platform-node";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-node";
import { Config, Effect, Layer, Schema } from "effect";
import { readFileSync } from "node:fs";

//#region src/index.ts
const DocumentTypeSchema = Schema.Literal("business_registration", "certificate_of_incorporation", "industry_licenses", "invoice", "receipt", "unknown");
const DocumentClassificationSchema = Schema.Struct({
	document_type: DocumentTypeSchema,
	confidence: Schema.Number,
	reasoning: Schema.String,
	secondary_classifications: Schema.Array(DocumentTypeSchema)
});
const CLASSIFY_PROMPT = `You are a document classification AI designed to identify and categorize uploaded documents. Your task is to analyze the user's input (text, image, or document) and classify it into one of the following categories:

## Document Types

1. **Business Registration (BR)** - Official documents registering a business entity
2. **Certificate of Incorporation (CI)** - Legal documents certifying company formation
3. **Industry Licenses** - Specialized licenses for specific business operations
4. **Invoice** - Commercial documents for products/services provided
5. **Receipt** - Financial documents recording transactions

## Output Format
Return your classification as a JSON Object with document_type, confidence, reasoning, and secondary_classifications.

## Confidence Levels
- **0.90-1.00**: Clear classification
- **0.70-0.89**: Probable classification
- **0.50-0.69**: Uncertain classification
- **Below 0.50**: Unable to classify confidently
`;
const OtelLayer = NodeSdk.layer(() => {
	const auth = Buffer.from(`${process.env.LANGFUSE_PUBLIC_KEY}:${process.env.LANGFUSE_SECRET_KEY}`).toString("base64");
	console.log("🔧 Initializing OpenTelemetry with Langfuse...");
	return {
		resource: {
			serviceName: "idp-service-minimal",
			serviceVersion: "1.0.0"
		},
		spanProcessor: new BatchSpanProcessor(new OTLPTraceExporter({
			url: process.env.LANGFUSE_OTEL_BASE_URL,
			headers: { Authorization: `Basic ${auth}` }
		}), {
			maxQueueSize: 2048,
			maxExportBatchSize: 512,
			scheduledDelayMillis: 5e3
		})
	};
});
const OpenAi = OpenAiClient.layerConfig({
	apiKey: Config.redacted("OPENAI_API_KEY"),
	apiUrl: Config.string("OPENAI_API_BASE_URL")
});
const OpenAiWithHttp = Layer.provide(OpenAi, NodeHttpClient.layerUndici);
const classification = (params) => Effect.gen(function* () {
	const userContent = [];
	const promptToUse = params.customPrompt || CLASSIFY_PROMPT;
	const promptVersion = params.promptVersion || "v1";
	const tags = ["classification", ...params.metadata?.tags || []];
	if (params.flagForAnnotation) tags.push("needs-annotation");
	yield* Effect.annotateCurrentSpan({
		"langfuse.trace.name": "document-classification",
		"langfuse.trace.userId": params.metadata?.userId || "unknown",
		"langfuse.trace.sessionId": params.metadata?.sessionId || "",
		"langfuse.trace.metadata.doc_count": params.docs?.length || 0,
		"langfuse.trace.metadata.prompt_version": promptVersion,
		"langfuse.trace.metadata.document_name": params.metadata?.documentName || "",
		"langfuse.trace.metadata.flagged_for_annotation": params.flagForAnnotation || false,
		"langfuse.trace.metadata.annotation_queue_id": params.annotationQueueId || "",
		"langfuse.trace.tags": JSON.stringify(tags),
		...params.metadata ? Object.fromEntries(Object.entries(params.metadata).filter(([key]) => ![
			"userId",
			"sessionId",
			"documentName",
			"tags"
		].includes(key)).map(([key, value]) => [`langfuse.trace.metadata.${key}`, String(value)])) : {}
	});
	if (params.docs && params.docs.length > 0) {
		userContent.push({
			type: "text",
			text: "Please classify data from these documents and return it in the structured format."
		});
		for (const doc of params.docs) userContent.push({
			type: "file",
			data: doc.file,
			mediaType: doc.mediaType,
			options: { openai: { imageDetail: "auto" } }
		});
	}
	if (params.docString) userContent.push({
		type: "text",
		text: `Please classify data from these documents and return it in the structured format. Document content: ${params.docString}`
	});
	const otelTraceId = yield* Tracer.currentOtelSpan.pipe(Effect.map((span) => span.spanContext().traceId), Effect.catchAll(() => {
		console.warn("⚠️ Could not get OpenTelemetry trace ID");
		return Effect.succeed("unknown");
	}));
	console.log("📍 Captured trace ID:", otelTraceId);
	const userMessageContent = yield* Effect.forEach(userContent, (item) => Effect.gen(function* () {
		if (item.type === "text") return {
			type: "text",
			text: item.text
		};
		const contentBytes = item.data instanceof Uint8Array ? item.data : new Uint8Array(item.data);
		yield* Effect.sync(() => console.log(`📦 Converting media to base64: ${item.mediaType} (${contentBytes.length} bytes)`));
		const base64Data = yield* Effect.sync(() => Buffer.from(contentBytes).toString("base64"));
		const dataUrl = `data:${item.mediaType};base64,${base64Data}`;
		yield* Effect.sync(() => console.log(`✅ Base64 conversion complete: ${dataUrl.substring(0, 50)}...`));
		if (item.mediaType.startsWith("image/")) return {
			type: "image_url",
			image_url: { url: dataUrl }
		};
		return {
			type: "text",
			text: `[File: ${item.mediaType}]\n${dataUrl}`
		};
	}), { concurrency: "unbounded" });
	const inputForLangfuse = [{
		role: "system",
		content: promptToUse
	}, {
		role: "user",
		content: userMessageContent
	}];
	yield* Effect.annotateCurrentSpan({ "langfuse.observation.input": JSON.stringify(inputForLangfuse) });
	const response = yield* LanguageModel.generateObject({
		prompt: [{
			role: "system",
			content: promptToUse
		}, {
			role: "user",
			content: userContent
		}],
		objectName: "classify_result",
		schema: DocumentClassificationSchema
	});
	yield* Effect.annotateCurrentSpan({
		"langfuse.observation.output": JSON.stringify(response.value),
		"langfuse.observation.metadata.model_confidence": response.value.confidence
	});
	console.log(`✅ Classification complete, trace ID: ${otelTraceId}`);
	return {
		...response.value,
		_meta: {
			traceId: otelTraceId,
			promptVersion,
			flaggedForAnnotation: params.flagForAnnotation,
			annotationQueueId: params.annotationQueueId
		}
	};
}).pipe(Effect.withSpan("document-classification"));
async function classifyDocumentMinimal(params) {
	const Llama4 = OpenAiLanguageModel.model("meta-llama/llama-4-maverick");
	const program = classification(params).pipe(Effect.provide(Llama4), Effect.provide(OpenAiWithHttp), Effect.provide(OtelLayer));
	return Effect.runPromise(program);
}
async function test() {
	const result = await classifyDocumentMinimal({
		docs: [{
			file: readFileSync("./public/sample-receipt.jpg"),
			mediaType: "image/jpeg"
		}],
		metadata: {
			userId: "test-user",
			sessionId: "test-session",
			documentName: "sample-receipt.jpg",
			tags: ["test", "minimal-reproduce"]
		},
		flagForAnnotation: true,
		annotationQueueId: "test-queue"
	});
	console.log("Classification result:", result);
}
test().catch(console.error);

//#endregion
export { classification, classifyDocumentMinimal };