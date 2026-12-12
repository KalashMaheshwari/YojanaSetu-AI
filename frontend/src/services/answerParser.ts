import { SourceReference, StructuredSchemeAnswer } from "../types/api";

type SectionKey =
  | "schemeName"
  | "overview"
  | "eligibility"
  | "benefits"
  | "requiredDocuments"
  | "applicationProcess"
  | "whereToApply"
  | "lastUpdated";

const HEADING_PATTERNS: Array<{ key: SectionKey; pattern: RegExp }> = [
  {
    key: "schemeName",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:scheme\s*name|name\s*of\s*scheme|योजना\s*का\s*नाम|योजनेचे\s*नाव)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "overview",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:overview|summary|about\s*the\s*scheme|सारांश|योजना\s*परिचय|संक्षिप्त\s*माहिती|माहिती)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "eligibility",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:eligibility(?:\s*criteria)?|who\s*can\s*apply|पात्रता(?:\s*शर्तें|\s*मानदंड)?|पात्रतेचे\s*निकष)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "benefits",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:benefits|key\s*benefits|financial\s*assistance|लाभ|योजना\s*के\s*लाभ|योजनेचे\s*लाभ)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "requiredDocuments",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:required\s*documents|documents\s*required|documents|आवश्यक\s*दस्तावेज़|आवश्यक\s*दस्तावेज|आवश्यक\s*कागदपत्रे|कागदपत्रे)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "applicationProcess",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:application\s*process|how\s*to\s*apply|steps\s*to\s*apply|आवेदन\s*प्रक्रिया|आवेदन\s*कैसे\s*करें|अर्ज\s*प्रक्रिया|अर्ज\s*कसा\s*करावा)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "whereToApply",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:where\s*to\s*apply|apply\s*at|official\s*portal|आवेदन\s*कहाँ\s*करें|अर्ज\s*कुठे\s*करावा)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
  {
    key: "lastUpdated",
    pattern:
      /^(?:#{1,3}\s*)?(?:\*{1,2})?(?:last\s*updated|as\s*of|updated\s*on|अंतिम\s*अद्यतन|शेवटचे\s*अद्यतन)\s*[:\-–]?(?:\*{1,2})?\s*[:\-–]?\s*(.*)$/i,
  },
];

function toStringArray(value: unknown): string[] | undefined {
  if (Array.isArray(value)) {
    const items = value
      .map((item) => String(item).trim())
      .filter((item) => item.length > 0);
    return items.length > 0 ? items : undefined;
  }
  if (typeof value === "string" && value.trim()) {
    const items = value
      .split(/\n+/)
      .map((line) => line.replace(/^[-•*\d.)]+\s*/, "").trim())
      .filter(Boolean);
    return items.length > 0 ? items : undefined;
  }
  return undefined;
}

function cleanBulletLine(line: string): string {
  return line.replace(/^(?:[-•*]|\d+[.)])\s+/, "").trim();
}

function tryParseJsonAnswer(raw: string): StructuredSchemeAnswer | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
    return null;
  }
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    const result: StructuredSchemeAnswer = {
      schemeName:
        typeof parsed.scheme_name === "string"
          ? parsed.scheme_name
          : typeof parsed.schemeName === "string"
            ? parsed.schemeName
            : undefined,
      overview:
        typeof parsed.overview === "string"
          ? parsed.overview
          : typeof parsed.summary === "string"
            ? parsed.summary
            : undefined,
      eligibility: toStringArray(parsed.eligibility),
      benefits: toStringArray(parsed.benefits),
      requiredDocuments: toStringArray(
        parsed.required_documents ?? parsed.requiredDocuments ?? parsed.documents
      ),
      applicationProcess: toStringArray(
        parsed.application_process ??
          parsed.applicationProcess ??
          parsed.how_to_apply
      ),
      whereToApply:
        typeof parsed.where_to_apply === "string"
          ? parsed.where_to_apply
          : typeof parsed.whereToApply === "string"
            ? parsed.whereToApply
            : undefined,
      lastUpdated:
        typeof parsed.last_updated === "string"
          ? parsed.last_updated
          : typeof parsed.lastUpdated === "string"
            ? parsed.lastUpdated
            : undefined,
    };

    const hasAnyField = Object.values(result).some((v) => v !== undefined);
    return hasAnyField ? result : null;
  } catch {
    return null;
  }
}

function extractLastUpdatedFromSources(
  sources: SourceReference[]
): string | undefined {
  for (const src of sources) {
    const candidate =
      src.last_updated ?? src.updated_at ?? src.as_of ?? src.published_date;
    if (typeof candidate === "string" && candidate.trim()) {
      return candidate.trim();
    }
  }
  return undefined;
}

/**
 * Parses an answer string (JSON, sectioned text, or plain prose) and source
 * metadata without fabricating missing fields.
 */
export function parseStructuredAnswer(
  answerText: string | null | undefined,
  sources: SourceReference[] = []
): StructuredSchemeAnswer {
  const text = (answerText ?? "").trim();
  const sourceUpdated = extractLastUpdatedFromSources(sources);

  if (!text) {
    return sourceUpdated ? { lastUpdated: sourceUpdated } : {};
  }

  const jsonParsed = tryParseJsonAnswer(text);
  if (jsonParsed) {
    return {
      ...jsonParsed,
      lastUpdated: jsonParsed.lastUpdated ?? sourceUpdated,
    };
  }

  const lines = text.split(/\r?\n/);
  const buckets: Record<SectionKey, string[]> = {
    schemeName: [],
    overview: [],
    eligibility: [],
    benefits: [],
    requiredDocuments: [],
    applicationProcess: [],
    whereToApply: [],
    lastUpdated: [],
  };

  let activeSection: SectionKey | null = null;
  let matchedSectionsCount = 0;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;

    let matchedHeading = false;
    for (const { key, pattern } of HEADING_PATTERNS) {
      const match = line.match(pattern);
      if (match) {
        activeSection = key;
        matchedHeading = true;
        matchedSectionsCount += 1;
        const inlineContent = match[1]?.trim();
        if (inlineContent) {
          buckets[key].push(cleanBulletLine(inlineContent));
        }
        break;
      }
    }

    if (!matchedHeading) {
      if (activeSection) {
        buckets[activeSection].push(cleanBulletLine(line));
      } else {
        // Preserve leading prose before the first matched heading instead of dropping it
        buckets.overview.push(cleanBulletLine(line));
      }
    }
  }

  if (matchedSectionsCount === 0) {
    return {
      rawTextFallback: text,
      ...(sourceUpdated ? { lastUpdated: sourceUpdated } : {}),
    };
  }

  const result: StructuredSchemeAnswer = {
    ...(buckets.schemeName.length > 0
      ? { schemeName: buckets.schemeName.join(" ") }
      : {}),
    ...(buckets.overview.length > 0
      ? { overview: buckets.overview.join(" ") }
      : {}),
    ...(buckets.eligibility.length > 0
      ? { eligibility: buckets.eligibility }
      : {}),
    ...(buckets.benefits.length > 0 ? { benefits: buckets.benefits } : {}),
    ...(buckets.requiredDocuments.length > 0
      ? { requiredDocuments: buckets.requiredDocuments }
      : {}),
    ...(buckets.applicationProcess.length > 0
      ? { applicationProcess: buckets.applicationProcess }
      : {}),
    ...(buckets.whereToApply.length > 0
      ? { whereToApply: buckets.whereToApply.join(" ") }
      : {}),
    ...(buckets.lastUpdated.length > 0
      ? { lastUpdated: buckets.lastUpdated.join(" ") }
      : sourceUpdated
        ? { lastUpdated: sourceUpdated }
        : {}),
  };

  return result;
}
