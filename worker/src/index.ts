// GET /?url=https://example.com  ->  {"host", "score", "phishing"}
// The model runs inside the Worker: no external call, no stored URLs.
import { score } from './model.ts';

const THRESHOLD = 0.5;

export default {
  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url).searchParams.get('url');
    if (!url) {
      return Response.json(
        { error: 'Pass a URL to check, e.g. /?url=https://example.com' },
        { status: 400 },
      );
    }
    const result = score(url);
    return Response.json(
      { ...result, phishing: result.score >= THRESHOLD },
      { headers: { 'cache-control': 'no-store' } },
    );
  },
};
