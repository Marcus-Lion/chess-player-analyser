"""Marcus Lion documentation, logo and HTML status pages. No changes to API payloads."""
from html import escape
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.openapi.docs import get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html
from fastapi.responses import HTMLResponse, Response

LOGO = Path(__file__).with_name("claw-cropped-2.svg").read_bytes()
HEAD = """<meta name="theme-color" content="#081321">
<link rel="icon" href="/ml-brand.svg" type="image/svg+xml">
<style>
:root{color-scheme:dark;--bg:#081321;--ink:#f1f4f8;--panel:#12243a;--gold:#d4af67;--muted:#b5c1d1;--line:#34475d;--teal:#84c9cf}
html,body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
.ml-head{display:flex;align-items:center;gap:14px 32px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding:18px 4%;background:var(--bg)}
.ml-head a,.ml-message a{color:var(--gold);text-decoration:none}
.ml-head a:hover,.ml-message a:hover{text-decoration:underline}
.ml-head .ml-home{display:flex;gap:11px;align-items:center;letter-spacing:.12em;line-height:1.65;font-weight:700}
.ml-home small{display:block;color:var(--muted);letter-spacing:.2em;font-size:10px}
.ml-head nav{display:flex;gap:10px 20px;align-items:center;flex-wrap:wrap;font-size:14px}
.ml-head nav a{color:var(--ink)}.ml-head nav a[aria-current]{color:var(--gold);text-decoration:underline;text-underline-offset:6px}
.ml-message{margin:4vh 4%;color:var(--ink)}
.ml-head a:focus-visible,.ml-message a:focus-visible{outline:3px solid var(--teal);outline-offset:4px}
#swagger-ui{padding:0 2% 50px}
.swagger-ui .info{margin:32px 0}
.swagger-ui .info .title{font:650 clamp(26px,3.1vw,40px)/1.22 system-ui;letter-spacing:-.035em}
.swagger-ui :is(.info .title,.info p,.info li,.scheme-container,.opblock-tag,.opblock-tag small,.opblock .opblock-summary-path,.opblock .opblock-summary-description,.opblock .opblock-section-header h4,.opblock .opblock-section-header label,.opblock-body,.opblock-description-wrapper p,.opblock-title_normal p,.opblock-external-docs-wrapper p,.parameter__name,.parameter__type,.response-col_status,.response-col_links,.response-col_description,.model-title,.model,.model .property.primitive,.model-box,.tab li,.btn,.loading-container .loading:after,section.models h4,table thead tr th,table thead tr td,.servers-title,.servers>label,.renderedMarkdown p,.model-title__text,.parameter__in, .prop-format){color:var(--ink)}
.swagger-ui .opblock .opblock-section-header,.swagger-ui .scheme-container,.swagger-ui .model-box,.swagger-ui section.models .model-container,.swagger-ui section.models .model-container:hover,.swagger-ui .dialog-ux .modal-ux,.swagger-ui .opblock-tag:hover{background:var(--panel)}
.swagger-ui :is(a,.info a,.prop-type,.parameter__extension,.response-col_description__inner a){color:var(--teal)}
.swagger-ui :is(.opblock-tag,section.models,section.models h4,.btn,table thead tr th,table thead tr td){border-color:#54708c}
.swagger-ui :is(select,input[type=text],input[type=password],input[type=number],textarea,textarea.body-param__text){background-color:var(--bg);color:var(--ink);border-color:#607992}
.swagger-ui select{background-image:none;appearance:auto;padding-right:12px}
.swagger-ui .btn.execute{background:var(--gold);border-color:var(--gold);color:var(--bg)}
.swagger-ui .opblock-summary-method{color:#081321!important;text-shadow:none!important}
.swagger-ui .opblock.opblock-post .opblock-summary-method{background:#58d6af}
.swagger-ui .opblock.opblock-get .opblock-summary-method{background:#84b8ff}
#swagger-ui .opblock-control-arrow svg,#swagger-ui .expand-operation svg,#swagger-ui .expand-methods svg,#swagger-ui .arrow{fill:var(--muted)}
#swagger-ui .json-schema-2020-12{background:var(--panel);color:var(--ink)}
#swagger-ui .json-schema-2020-12 :is(strong,button,span,code,div){color:var(--ink)}
#swagger-ui .json-schema-2020-12 :is(button,code){background:transparent}
#swagger-ui .json-schema-2020-12 [class*="__type"],#swagger-ui .json-schema-2020-12 [class*="expand-deep"]{color:var(--teal)}
#reference [role="tab"][aria-selected="true"]{background:var(--bg);color:var(--ink);border:1px solid var(--gold)}
.swagger-ui .model-toggle:after{filter:invert(1)}
.swagger-ui .opblock-summary-path{overflow-wrap:anywhere}
.swagger-ui .opblock-body,.swagger-ui .model-container{overflow-x:auto}
#reference .api-content{color:var(--ink)}
#reference .menu-content{top:0!important}
@media(max-width:660px){.ml-head{gap:14px}.ml-head nav{gap:12px;font-size:13px}#swagger-ui{padding-inline:0}.swagger-ui .wrapper{padding:0 12px}.swagger-ui .opblock .opblock-summary{flex-wrap:wrap}.swagger-ui .opblock .opblock-summary-description{display:none}.swagger-ui .opblock .opblock-summary-path{font-size:13px;max-width:calc(100% - 98px)}}
</style>"""

REFERENCE = """
<div id="reference"></div>
<script src="https://cdn.jsdelivr.net/npm/redoc@2/bundles/redoc.standalone.js"></script>
<script>
if(window.Redoc) Redoc.init('/openapi.json',{
  disableGoogleFont:true,
  theme:{
    colors:{primary:{main:'#d4af67'},text:{primary:'#f1f4f8',secondary:'#b5c1d1'},
      border:{dark:'#34475d',light:'#34475d'},http:{get:'#2765a0',post:'#196655'},
      responses:{success:{backgroundColor:'#123438',color:'#85e6c9'},error:{backgroundColor:'#3e2530',color:'#ffb5a9'}}},
    typography:{fontFamily:'system-ui, sans-serif',headings:{fontFamily:'system-ui, sans-serif',fontWeight:'650'},
      code:{color:'#e7c47b',backgroundColor:'#12243a'},links:{color:'#84c9cf'}},
    sidebar:{backgroundColor:'#0d1c2e',textColor:'#b5c1d1',activeTextColor:'#d4af67'},
    rightPanel:{backgroundColor:'#12243a',textColor:'#f1f4f8'},
    codeBlock:{backgroundColor:'#081321'},schema:{nestedBackground:'#12243a',linesColor:'#475e78',typeNameColor:'#84c9cf'}
  }
},document.getElementById('reference'),()=>document.getElementById('help').hidden=true);
</script>"""


def header(name, home, active=""):
    links = [(home, name), ("/docs", "Swagger UI"), ("/redoc", "ReDoc"), ("/openapi.json", "OpenAPI")]
    nav = []
    for href, label in links:
        current = ' aria-current="page"' if active == href else ""
        nav.append(f'<a href="{escape(href)}"{current}>{escape(label)}</a>')
    return """<header class="ml-head"><a class="ml-home" href="https://marcuslion.com/">
    <img src="/ml-brand.svg" width="36" height="36" alt="">
    <span>MARCUS LION<small>QUANTITATIVE AI</small></span></a>
    <nav aria-label="Application">""" + "".join(nav) + "</nav></header>"


def page(title, body):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{escape(title)} | Marcus Lion</title>{HEAD}</head><body>{body}</body></html>"""


def message(name, title, status=200, home="/"):
    body = header(name, home) + f'<main class="ml-message"><h1>{escape(title)}</h1><a href="{escape(home)}">Return to {escape(name)}</a></main>'
    return HTMLResponse(page(title, body), status_code=status)


def install_logo(app):
    @app.get("/ml-brand.svg", include_in_schema=False)
    def logo():
        return Response(LOGO, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


def install_theme(app: FastAPI, name: str, home: str = "/"):
    install_logo(app)
    help_text = '<p class="ml-message" id="help">Loading API documentation… <a href="/openapi.json">Open the API schema</a></p>'

    @app.get("/docs", include_in_schema=False)
    def swagger():
        markup = get_swagger_ui_html(
            openapi_url=app.openapi_url, title=app.title + " · Swagger UI",
            swagger_favicon_url="/ml-brand.svg", oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        ).body.decode()
        # Keep FastAPI's Swagger bundle, presets and OAuth settings.
        return HTMLResponse(markup.replace("</head>", HEAD + "</head>")
                            .replace("<body>", "<body>" + header(name, home, "/docs"))
                            .replace('<div id="swagger-ui">', '<div id="swagger-ui">' + help_text))

    @app.get("/redoc", include_in_schema=False)
    def redoc():
        return HTMLResponse(page(name + " · ReDoc", header(name, home, "/redoc") + help_text + REFERENCE))

    @app.get(app.swagger_ui_oauth2_redirect_url, include_in_schema=False)
    def oauth_redirect():
        html = get_swagger_ui_oauth2_redirect_html().body.decode()
        return HTMLResponse(html.replace("</head>", HEAD + "</head>")
                            .replace("<body>", "<body>" + header(name, home)))

    @app.exception_handler(404)
    async def not_found(request: Request, exc):
        if (request.method == "GET" and "text/html" in request.headers.get("accept", "")
                and "endpoint" not in request.scope and not request.url.path.startswith("/api/")):
            return message(name, "Page not found", 404, home)
        return await http_exception_handler(request, exc)
