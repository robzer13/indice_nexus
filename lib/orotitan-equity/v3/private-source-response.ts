const NO_STORE_HEADERS = {
  "Cache-Control": "private, no-store, no-cache, max-age=0, must-revalidate",
  Pragma: "no-cache",
  Expires: "0",
  "X-Content-Type-Options": "nosniff",
};

export async function privateSourceResponse(input: {
  isAuthenticated: () => Promise<boolean>;
  loadBytes: () => Promise<Uint8Array>;
}): Promise<Response> {
  let authenticated = false;
  try {
    authenticated = await input.isAuthenticated();
  } catch {
    return Response.json({ error: "PRIVATE_SOURCE_UNAVAILABLE" }, {
      status: 503, headers: NO_STORE_HEADERS,
    });
  }
  if (!authenticated) {
    return Response.json({ error: "UNAUTHORIZED" }, {
      status: 401, headers: NO_STORE_HEADERS,
    });
  }
  try {
    const bytes = await input.loadBytes();
    const exactBody = new Uint8Array(bytes.byteLength);
    exactBody.set(bytes);
    return new Response(exactBody.buffer, {
      status: 200,
      headers: {
        ...NO_STORE_HEADERS,
        "Content-Type": "application/json; charset=utf-8",
      },
    });
  } catch {
    return Response.json({ error: "PRIVATE_SOURCE_UNAVAILABLE" }, {
      status: 503, headers: NO_STORE_HEADERS,
    });
  }
}
