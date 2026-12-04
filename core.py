import os, re, json, time, ast, subprocess, warnings
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ollama

# RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", '/content/results'))
# EXP1_PATH, EXP2_PATH = RESULTS_DIR / "exp1_results.json", RESULTS_DIR / "exp2_results_final.json"

_DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", _DEFAULT_RESULTS if _DEFAULT_RESULTS.exists() else '/content/results'))
EXP1_PATH = RESULTS_DIR / "exp1_results.json"
EXP2_FINAL = RESULTS_DIR / "exp2_results_final.json"
EXP2_PATH = RESULTS_DIR / "exp2_results.json"

CONTEXT_LINES = 3

LINE_WIDTH = 400

OLLAMA_HOST = 'http://localhost:11434'

MODEL_AGENT1 = 'qwen2.5-coder:14b'

MODEL_AGENT2 = 'deepseek-coder-v2:16b'

LLM_OPTS_AGENT1 = {'temperature': 0.1, 'num_ctx': 16384, 'num_predict': 3000}

LLM_OPTS_AGENT2 = {'temperature': 0.1, 'num_ctx': 6144, 'num_predict': 500}

USE_BANDIT = True

TAXONOMY = {'sql_injection': ('CWE-89', 'string-built SQL passed to execute()/raw()/text()'), 'nosql_injection': ('CWE-943', 'user data inside a Mongo/NoSQL query or $where'), 'command_injection': ('CWE-78', 'os.system/popen/subprocess(shell=True) with user data'), 'code_injection': ('CWE-94', 'eval/exec/compile/__import__ on user data'), 'ssti': ('CWE-1336', 'render_template_string / Template(user).render'), 'xss': ('CWE-79', 'user data returned as HTML unescaped, |safe, Markup, autoescape off'), 'xpath_injection': ('CWE-643', 'user data concatenated into XPath'), 'xxe': ('CWE-611', 'XML parser that resolves external entities'), 'http_header_injection': ('CWE-113', 'user data placed in a response header'), 'log_injection': ('CWE-117', 'unsanitised user data written to logs'), 'path_traversal': ('CWE-22', 'user-controlled path to open()/send_file/os.path.join'), 'unrestricted_file_upload': ('CWE-434', 'upload saved without type/extension/size check'), 'ssrf': ('CWE-918', 'server fetches a user-controlled URL'), 'open_redirect': ('CWE-601', 'redirect() to a user-controlled URL'), 'insecure_deserialization': ('CWE-502', 'pickle/yaml.load/marshal/jsonpickle on user data'), 'hardcoded_credentials': ('CWE-798', 'password, API key, SECRET_KEY, JWT secret literal in code'), 'weak_password_hash': ('CWE-328', 'md5/sha1/unsalted hash used for passwords'), 'weak_cryptography': ('CWE-327', 'DES/RC4/ECB, static IV, weak key'), 'plaintext_password_storage': ('CWE-256', 'password stored or compared in plaintext'), 'cleartext_sensitive_storage': ('CWE-312', 'passwords, card numbers, SSN or other PII stored or written unencrypted'), 'insecure_random': ('CWE-330', 'random module used for tokens, OTPs, session ids, passwords'), 'improper_certificate_validation': ('CWE-295', 'verify=False, CERT_NONE'), 'missing_authentication': ('CWE-306', 'sensitive route/handler with no login check'), 'missing_authorization': ('CWE-862', 'logged-in user can call an admin/privileged action'), 'idor': ('CWE-639', 'object fetched by user-supplied id without ownership check'), 'broken_authentication': ('CWE-287', 'bypassable login, JWT not verified, alg none'), 'missing_rate_limiting': ('CWE-307', 'login, OTP, password-reset or registration handler without attempt limiting (report on that handler)'), 'session_fixation': ('CWE-384', 'session id not rotated on login'), 'csrf': ('CWE-352', 'state-changing POST/PUT/DELETE handler without CSRF token, @csrf_exempt, CSRF disabled'), 'insecure_cookie': ('CWE-614', 'cookie without Secure flag'), 'cookie_without_httponly': ('CWE-1004', 'cookie without HttpOnly flag'), 'user_enumeration': ('CWE-204', 'login/reset answers differently for an unknown user and a wrong password'), 'mass_assignment': ('CWE-915', 'request data mapped onto model fields wholesale'), 'debug_mode': ('CWE-215', 'DEBUG=True, app.run(debug=True)'), 'error_message_exposure': ('CWE-209', 'stack trace / exception text returned to the client'), 'sensitive_data_in_logs': ('CWE-532', 'passwords, tokens or PII written to logs'), 'sensitive_data_exposure': ('CWE-200', 'response returns passwords, hashes, tokens, keys, PII or whole user records; data of other users shown'), 'cors_misconfiguration': ('CWE-942', 'Access-Control-Allow-Origin * or reflected origin with credentials'), 'clickjacking': ('CWE-1021', 'no X-Frame-Options / frame-ancestors'), 'security_misconfiguration': ('CWE-16', 'insecure framework settings: ALLOWED_HOSTS *, default SECRET_KEY, missing security headers, permissive file permissions'), 'denial_of_service': ('CWE-400', 'ReDoS, unbounded loop/size from user input')}

CLASS_CWE = {'sql_injection': 'CWE-89', 'nosql_injection': 'CWE-943', 'command_injection': 'CWE-78', 'code_injection': 'CWE-94', 'ssti': 'CWE-1336', 'xss': 'CWE-79', 'xpath_injection': 'CWE-643', 'xxe': 'CWE-611', 'http_header_injection': 'CWE-113', 'log_injection': 'CWE-117', 'path_traversal': 'CWE-22', 'unrestricted_file_upload': 'CWE-434', 'ssrf': 'CWE-918', 'open_redirect': 'CWE-601', 'insecure_deserialization': 'CWE-502', 'hardcoded_credentials': 'CWE-798', 'weak_password_hash': 'CWE-328', 'weak_cryptography': 'CWE-327', 'plaintext_password_storage': 'CWE-256', 'cleartext_sensitive_storage': 'CWE-312', 'insecure_random': 'CWE-330', 'improper_certificate_validation': 'CWE-295', 'missing_authentication': 'CWE-306', 'missing_authorization': 'CWE-862', 'idor': 'CWE-639', 'broken_authentication': 'CWE-287', 'missing_rate_limiting': 'CWE-307', 'session_fixation': 'CWE-384', 'csrf': 'CWE-352', 'insecure_cookie': 'CWE-614', 'cookie_without_httponly': 'CWE-1004', 'user_enumeration': 'CWE-204', 'mass_assignment': 'CWE-915', 'debug_mode': 'CWE-215', 'error_message_exposure': 'CWE-209', 'sensitive_data_in_logs': 'CWE-532', 'sensitive_data_exposure': 'CWE-200', 'cors_misconfiguration': 'CWE-942', 'clickjacking': 'CWE-1021', 'security_misconfiguration': 'CWE-16', 'denial_of_service': 'CWE-400'}

CWE_TEXT = '- sql_injection = CWE-89: string-built SQL passed to execute()/raw()/text()\n- nosql_injection = CWE-943: user data inside a Mongo/NoSQL query or $where\n- command_injection = CWE-78: os.system/popen/subprocess(shell=True) with user data\n- code_injection = CWE-94: eval/exec/compile/__import__ on user data\n- ssti = CWE-1336: render_template_string / Template(user).render\n- xss = CWE-79: user data returned as HTML unescaped, |safe, Markup, autoescape off\n- xpath_injection = CWE-643: user data concatenated into XPath\n- xxe = CWE-611: XML parser that resolves external entities\n- http_header_injection = CWE-113: user data placed in a response header\n- log_injection = CWE-117: unsanitised user data written to logs\n- path_traversal = CWE-22: user-controlled path to open()/send_file/os.path.join\n- unrestricted_file_upload = CWE-434: upload saved without type/extension/size check\n- ssrf = CWE-918: server fetches a user-controlled URL\n- open_redirect = CWE-601: redirect() to a user-controlled URL\n- insecure_deserialization = CWE-502: pickle/yaml.load/marshal/jsonpickle on user data\n- hardcoded_credentials = CWE-798: password, API key, SECRET_KEY, JWT secret literal in code\n- weak_password_hash = CWE-328: md5/sha1/unsalted hash used for passwords\n- weak_cryptography = CWE-327: DES/RC4/ECB, static IV, weak key\n- plaintext_password_storage = CWE-256: password stored or compared in plaintext\n- cleartext_sensitive_storage = CWE-312: passwords, card numbers, SSN or other PII stored or written unencrypted\n- insecure_random = CWE-330: random module used for tokens, OTPs, session ids, passwords\n- improper_certificate_validation = CWE-295: verify=False, CERT_NONE\n- missing_authentication = CWE-306: sensitive route/handler with no login check\n- missing_authorization = CWE-862: logged-in user can call an admin/privileged action\n- idor = CWE-639: object fetched by user-supplied id without ownership check\n- broken_authentication = CWE-287: bypassable login, JWT not verified, alg none\n- missing_rate_limiting = CWE-307: login, OTP, password-reset or registration handler without attempt limiting (report on that handler)\n- session_fixation = CWE-384: session id not rotated on login\n- csrf = CWE-352: state-changing POST/PUT/DELETE handler without CSRF token, @csrf_exempt, CSRF disabled\n- insecure_cookie = CWE-614: cookie without Secure flag\n- cookie_without_httponly = CWE-1004: cookie without HttpOnly flag\n- user_enumeration = CWE-204: login/reset answers differently for an unknown user and a wrong password\n- mass_assignment = CWE-915: request data mapped onto model fields wholesale\n- debug_mode = CWE-215: DEBUG=True, app.run(debug=True)\n- error_message_exposure = CWE-209: stack trace / exception text returned to the client\n- sensitive_data_in_logs = CWE-532: passwords, tokens or PII written to logs\n- sensitive_data_exposure = CWE-200: response returns passwords, hashes, tokens, keys, PII or whole user records; data of other users shown\n- cors_misconfiguration = CWE-942: Access-Control-Allow-Origin * or reflected origin with credentials\n- clickjacking = CWE-1021: no X-Frame-Options / frame-ancestors\n- security_misconfiguration = CWE-16: insecure framework settings: ALLOWED_HOSTS *, default SECRET_KEY, missing security headers, permissive file permissions\n- denial_of_service = CWE-400: ReDoS, unbounded loop/size from user input'

CLASS_TEXT = '- sql_injection: string-built SQL passed to execute()/raw()/text()\n- nosql_injection: user data inside a Mongo/NoSQL query or $where\n- command_injection: os.system/popen/subprocess(shell=True) with user data\n- code_injection: eval/exec/compile/__import__ on user data\n- ssti: render_template_string / Template(user).render\n- xss: user data returned as HTML unescaped, |safe, Markup, autoescape off\n- xpath_injection: user data concatenated into XPath\n- xxe: XML parser that resolves external entities\n- http_header_injection: user data placed in a response header\n- log_injection: unsanitised user data written to logs\n- path_traversal: user-controlled path to open()/send_file/os.path.join\n- unrestricted_file_upload: upload saved without type/extension/size check\n- ssrf: server fetches a user-controlled URL\n- open_redirect: redirect() to a user-controlled URL\n- insecure_deserialization: pickle/yaml.load/marshal/jsonpickle on user data\n- hardcoded_credentials: password, API key, SECRET_KEY, JWT secret literal in code\n- weak_password_hash: md5/sha1/unsalted hash used for passwords\n- weak_cryptography: DES/RC4/ECB, static IV, weak key\n- plaintext_password_storage: password stored or compared in plaintext\n- cleartext_sensitive_storage: passwords, card numbers, SSN or other PII stored or written unencrypted\n- insecure_random: random module used for tokens, OTPs, session ids, passwords\n- improper_certificate_validation: verify=False, CERT_NONE\n- missing_authentication: sensitive route/handler with no login check\n- missing_authorization: logged-in user can call an admin/privileged action\n- idor: object fetched by user-supplied id without ownership check\n- broken_authentication: bypassable login, JWT not verified, alg none\n- missing_rate_limiting: login, OTP, password-reset or registration handler without attempt limiting (report on that handler)\n- session_fixation: session id not rotated on login\n- csrf: state-changing POST/PUT/DELETE handler without CSRF token, @csrf_exempt, CSRF disabled\n- insecure_cookie: cookie without Secure flag\n- cookie_without_httponly: cookie without HttpOnly flag\n- user_enumeration: login/reset answers differently for an unknown user and a wrong password\n- mass_assignment: request data mapped onto model fields wholesale\n- debug_mode: DEBUG=True, app.run(debug=True)\n- error_message_exposure: stack trace / exception text returned to the client\n- sensitive_data_in_logs: passwords, tokens or PII written to logs\n- sensitive_data_exposure: response returns passwords, hashes, tokens, keys, PII or whole user records; data of other users shown\n- cors_misconfiguration: Access-Control-Allow-Origin * or reflected origin with credentials\n- clickjacking: no X-Frame-Options / frame-ancestors\n- security_misconfiguration: insecure framework settings: ALLOWED_HOSTS *, default SECRET_KEY, missing security headers, permissive file permissions\n- denial_of_service: ReDoS, unbounded loop/size from user input'

CWE_TO_CLASS = {'CWE-89': 'sql_injection', 'CWE-943': 'nosql_injection', 'CWE-78': 'command_injection', 'CWE-94': 'code_injection', 'CWE-1336': 'ssti', 'CWE-79': 'xss', 'CWE-643': 'xpath_injection', 'CWE-611': 'xxe', 'CWE-113': 'http_header_injection', 'CWE-117': 'log_injection', 'CWE-22': 'path_traversal', 'CWE-434': 'unrestricted_file_upload', 'CWE-918': 'ssrf', 'CWE-601': 'open_redirect', 'CWE-502': 'insecure_deserialization', 'CWE-798': 'hardcoded_credentials', 'CWE-328': 'weak_password_hash', 'CWE-327': 'weak_cryptography', 'CWE-256': 'plaintext_password_storage', 'CWE-312': 'cleartext_sensitive_storage', 'CWE-330': 'insecure_random', 'CWE-295': 'improper_certificate_validation', 'CWE-306': 'missing_authentication', 'CWE-862': 'missing_authorization', 'CWE-639': 'idor', 'CWE-287': 'broken_authentication', 'CWE-307': 'missing_rate_limiting', 'CWE-384': 'session_fixation', 'CWE-352': 'csrf', 'CWE-614': 'insecure_cookie', 'CWE-1004': 'cookie_without_httponly', 'CWE-204': 'user_enumeration', 'CWE-915': 'mass_assignment', 'CWE-215': 'debug_mode', 'CWE-209': 'error_message_exposure', 'CWE-532': 'sensitive_data_in_logs', 'CWE-200': 'sensitive_data_exposure', 'CWE-942': 'cors_misconfiguration', 'CWE-1021': 'clickjacking', 'CWE-16': 'security_misconfiguration', 'CWE-400': 'denial_of_service'}

CLASS_ALIASES = {'reflected_xss': 'xss', 'stored_xss': 'xss', 'dom_xss': 'xss', 'hardcoded_secret': 'hardcoded_credentials', 'weak_hash': 'weak_password_hash', 'missing_access_control': 'missing_authorization', 'broken_access_control': 'idor', 'redos': 'denial_of_service', 'weak_prng': 'insecure_random', 'file_upload': 'unrestricted_file_upload', 'information_disclosure': 'sensitive_data_exposure', 'os_command_injection': 'command_injection', 'template_injection': 'ssti', 'rce': 'code_injection'}

FAMILY_OF = {'CWE-89': 'sqli', 'CWE-564': 'sqli', 'CWE-943': 'sqli', 'CWE-79': 'xss', 'CWE-80': 'xss', 'CWE-78': 'cmd', 'CWE-77': 'cmd', 'CWE-94': 'code', 'CWE-95': 'code', 'CWE-1336': 'code', 'CWE-22': 'path', 'CWE-23': 'path', 'CWE-73': 'path', 'CWE-306': 'auth', 'CWE-862': 'auth', 'CWE-287': 'auth', 'CWE-284': 'auth', 'CWE-285': 'auth', 'CWE-863': 'auth', 'CWE-639': 'auth', 'CWE-798': 'secret', 'CWE-259': 'secret', 'CWE-321': 'secret', 'CWE-327': 'crypto', 'CWE-328': 'crypto', 'CWE-916': 'crypto', 'CWE-614': 'cookie', 'CWE-1004': 'cookie', 'CWE-200': 'info', 'CWE-209': 'info', 'CWE-532': 'info', 'CWE-215': 'info'}

SKIP_DIRS = {'dist', '__pycache__', 'migrations', '.pytest_cache', 'site-packages', 'env', 'node_modules', 'venv', '.venv', '.mypy_cache', '.tox', '.env', 'build', '.git'}

TEST_RE = re.compile('(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\\.py$|_tests?\\.py$|(^|/)conftest\\.py$', 32)

AUTH_DECOS = re.compile('login_required|jwt_required|auth_required|requires_auth|token_required|permission_required|user_passes_test|staff_member_required|admin_required|authenticated|Depends\\(.*(auth|user|token)', 34)

ROUTE_DECOS = re.compile('\\.(route|get|post|put|delete|patch|api_route|websocket)\\(|^api_view|^action', 34)

HINT_PATTERNS = [('\\.execute(many)?\\s*\\(\\s*(f[\\"\']|[\\"\'].*(%|\\+|\\.format|\\{))|\\.execute\\(\\s*\\w*(query|sql|stmt)\\w*\\s*[,)]|\\.raw\\(|text\\(\\s*f[\\"\']|cursor\\.execute\\([^,)]*\\+', 'sql_injection'), ('\\$where|\\.find\\(\\s*\\{?.*request|json\\.loads\\(.*request.*\\)\\s*\\)', 'nosql_injection'), ('os\\.system|os\\.popen|subprocess\\.\\w+\\(.*shell\\s*=\\s*True|commands\\.getoutput|pty\\.spawn', 'command_injection'), ('(?<![\\w.])(eval|exec|compile)\\s*\\(|__import__\\(|importlib\\.import_module\\(', 'code_injection'), ('render_template_string|Template\\(.*\\)\\.render|jinja2\\.Environment|from_string\\(', 'ssti'), ('\\|\\s*safe|Markup\\(|mark_safe|autoescape\\s*(=\\s*False|false)|make_response\\(.*(\\+|%|format|f[\\"\'])|HttpResponse\\(.*(\\+|%|format|f[\\"\'])|return\\s+f?[\\"\']\\s*<', 'xss'), ('xpath\\(|etree\\.XPath|\\.findall\\(.*\\+', 'xpath_injection'), ('lxml|etree\\.(parse|fromstring|XMLParser)|minidom\\.parse|xml\\.sax|resolve_entities|XMLParser\\(', 'xxe'), ('open\\(.*(request|filename|path|file)|send_file\\(|send_from_directory\\(|os\\.path\\.join\\(.*request|FileResponse\\(|static_file\\(', 'path_traversal'), ('\\.save\\(.*filename|request\\.files|UploadFile|FileField', 'unrestricted_file_upload'), ('requests\\.(get|post|put|request)\\(|urllib\\.request\\.urlopen|urlopen\\(|httpx\\.|aiohttp\\.ClientSession', 'ssrf'), ('redirect\\(.*request|HttpResponseRedirect\\(.*(request|next|url)|redirect\\(\\s*(next|url|target|return_to)', 'open_redirect'), ('pickle\\.loads?|cPickle|yaml\\.load\\((?!.*SafeLoader)|yaml\\.unsafe_load|marshal\\.loads|jsonpickle|shelve\\.open|dill\\.loads', 'insecure_deserialization'), ('(?i)(password|passwd|pwd|secret|api_?key|token|private_key|SECRET_KEY|jwt_secret)\\w*\\s*[:=]\\s*[\\"\'][^\\"\']{3,}[\\"\']', 'hardcoded_credentials'), ('hashlib\\.(md5|sha1)\\(|md5\\(|sha1\\(|MD5\\.new', 'weak_password_hash'), ('DES\\.|ARC4|Blowfish|MODE_ECB|AES\\.new\\([^)]*\\)\\s*$', 'weak_cryptography'), ('(?<![\\w.])random\\.(random|randint|choice|choices|randrange|getrandbits)\\(|uuid1\\(', 'insecure_random'), ('verify\\s*=\\s*False|CERT_NONE|check_hostname\\s*=\\s*False|_create_unverified_context', 'improper_certificate_validation'), ('jwt\\.decode\\(.*(verify\\s*=\\s*False|verify_signature[\\"\']?\\s*:\\s*False|algorithms=\\[?[\\"\']none)|options=\\{[\\"\']verify', 'broken_authentication'), ('csrf_exempt|WTF_CSRF_ENABLED\\s*=\\s*False|CSRF_ENABLED\\s*=\\s*False|csrf\\s*=\\s*False|CsrfViewMiddleware', 'csrf'), ('set_cookie\\(|SESSION_COOKIE_SECURE\\s*=\\s*False|SESSION_COOKIE_HTTPONLY\\s*=\\s*False|CSRF_COOKIE_SECURE|httponly\\s*=\\s*False|secure\\s*=\\s*False', 'insecure_cookie'), ('DEBUG\\s*=\\s*True|debug\\s*=\\s*True|DEBUG_PROPAGATE|debug_toolbar|\\.run\\(.*debug', 'debug_mode'), ('traceback\\.format_exc|str\\(e\\)|repr\\(e\\)|exc_info|return.*\\b(e|ex|err|exception)\\b\\s*[,)}]', 'error_message_exposure'), ('(log|logger|logging)\\.\\w+\\(.*(password|token|secret|ssn|card)', 'sensitive_data_in_logs'), ('Access-Control-Allow-Origin|CORS\\(|CORS_ORIGIN_ALLOW_ALL|allow_origins=\\[\\s*[\\"\']\\*', 'cors_misconfiguration'), ('re\\.(compile|match|search|fullmatch|findall)\\(.*(request|input|\\+)|\\(\\.\\*\\)\\+|\\(\\w\\+\\)\\+', 'denial_of_service'), ('\\*\\*request\\.(json|form|args|data|get_json)|setattr\\(.*request|\\.update\\(\\s*request\\.|__dict__\\.update', 'mass_assignment'), ('session\\[.*\\]\\s*=.*request|session_id\\s*=\\s*request', 'session_fixation')]

USER_INPUT_RE = re.compile('request\\.(args|form|values|json|data|files|cookies|headers|GET|POST|body|query_params|path_params|get_json|get_argument|query)|get_argument\\(|self\\.request|input\\(|sys\\.argv|Query\\(|Form\\(|Body\\(|Path\\(|params\\[', 32)

AUTH_FUNC_RE = re.compile('login|logon|signin|sign_in|register|signup|sign_up|reset|forgot|password|otp|token|admin|auth', 34)

MAX_FILE_LINES = 450

A1_SCHEMA = {'type': 'object', 'properties': {'findings': {'type': 'array', 'items': {'type': 'object', 'properties': {'line_number': {'type': 'integer'}, 'vulnerability_class': {'type': 'string', 'enum': ['sql_injection', 'nosql_injection', 'command_injection', 'code_injection', 'ssti', 'xss', 'xpath_injection', 'xxe', 'http_header_injection', 'log_injection', 'path_traversal', 'unrestricted_file_upload', 'ssrf', 'open_redirect', 'insecure_deserialization', 'hardcoded_credentials', 'weak_password_hash', 'weak_cryptography', 'plaintext_password_storage', 'cleartext_sensitive_storage', 'insecure_random', 'improper_certificate_validation', 'missing_authentication', 'missing_authorization', 'idor', 'broken_authentication', 'missing_rate_limiting', 'session_fixation', 'csrf', 'insecure_cookie', 'cookie_without_httponly', 'user_enumeration', 'mass_assignment', 'debug_mode', 'error_message_exposure', 'sensitive_data_in_logs', 'sensitive_data_exposure', 'cors_misconfiguration', 'clickjacking', 'security_misconfiguration', 'denial_of_service']}, 'code_snippet': {'type': 'string'}, 'source': {'type': 'string'}, 'evidence': {'type': 'string'}, 'confidence_score': {'type': 'number'}}, 'required': ['line_number', 'vulnerability_class', 'code_snippet', 'evidence', 'confidence_score']}}}, 'required': ['findings']}

A1_REPO_SCHEMA = {'type': 'object', 'properties': {'findings': {'type': 'array', 'items': {'type': 'object', 'properties': {'line_number': {'type': 'integer'}, 'vulnerability_class': {'type': 'string', 'enum': ['sql_injection', 'nosql_injection', 'command_injection', 'code_injection', 'ssti', 'xss', 'xpath_injection', 'xxe', 'http_header_injection', 'log_injection', 'path_traversal', 'unrestricted_file_upload', 'ssrf', 'open_redirect', 'insecure_deserialization', 'hardcoded_credentials', 'weak_password_hash', 'weak_cryptography', 'plaintext_password_storage', 'cleartext_sensitive_storage', 'insecure_random', 'improper_certificate_validation', 'missing_authentication', 'missing_authorization', 'idor', 'broken_authentication', 'missing_rate_limiting', 'session_fixation', 'csrf', 'insecure_cookie', 'cookie_without_httponly', 'user_enumeration', 'mass_assignment', 'debug_mode', 'error_message_exposure', 'sensitive_data_in_logs', 'sensitive_data_exposure', 'cors_misconfiguration', 'clickjacking', 'security_misconfiguration', 'denial_of_service']}, 'code_snippet': {'type': 'string'}, 'source': {'type': 'string'}, 'evidence': {'type': 'string'}, 'confidence_score': {'type': 'number'}, 'file': {'type': 'string'}}, 'required': ['line_number', 'vulnerability_class', 'code_snippet', 'evidence', 'confidence_score', 'file']}}}, 'required': ['findings']}

A2_SCHEMA = {'type': 'object', 'properties': {'source': {'type': 'string'}, 'sink': {'type': 'string'}, 'defense': {'type': 'string'}, 'decision': {'type': 'string', 'enum': ['real', 'false_positive']}, 'vulnerability_class': {'type': 'string'}, 'line_number': {'type': 'integer'}, 'confidence_score': {'type': 'number'}}, 'required': ['source', 'sink', 'defense', 'decision', 'vulnerability_class', 'line_number', 'confidence_score']}

FUZZY_CLASS = [('nosql|mongo', 'nosql_injection'), ('sql', 'sql_injection'), ('xss|cross.?site.?script', 'xss'), ('csrf|request.?forgery', 'csrf'), ('ssti|template', 'ssti'), ('command|os_?cmd|shell', 'command_injection'), ('eval|code.?(injection|execution)|rce', 'code_injection'), ('deserial|pickle|yaml', 'insecure_deserialization'), ('traversal|directory|lfi|file.?inclusion', 'path_traversal'), ('upload', 'unrestricted_file_upload'), ('ssrf|server.?side.?request', 'ssrf'), ('redirect', 'open_redirect'), ('xxe|xml.?external', 'xxe'), ('xpath', 'xpath_injection'), ('idor|direct.?object', 'idor'), ('rate.?limit|brute', 'missing_rate_limiting'), ('enumerat', 'user_enumeration'), ('session.?fix', 'session_fixation'), ('httponly', 'cookie_without_httponly'), ('cookie', 'insecure_cookie'), ('cors', 'cors_misconfiguration'), ('clickjack|frame', 'clickjacking'), ('debug', 'debug_mode'), ('stack|traceback|error|exception', 'error_message_exposure'), ('log.*(sensitive|password|secret|token)', 'sensitive_data_in_logs'), ('log', 'log_injection'), ('header|crlf', 'http_header_injection'), ('hard.?coded|secret|credential|api.?key', 'hardcoded_credentials'), ('plain.?text.?password|password.?stor', 'plaintext_password_storage'), ('md5|sha1|weak.?hash|password.?hash', 'weak_password_hash'), ('random|prng', 'insecure_random'), ('certificate|ssl|tls', 'improper_certificate_validation'), ('crypt|cipher|ecb', 'weak_cryptography'), ('mass.?assign', 'mass_assignment'), ('authori[sz]|access.?control|privilege', 'missing_authorization'), ('jwt|broken.?auth|auth.*bypass', 'broken_authentication'), ('authentica', 'missing_authentication'), ('cleartext|unencrypt|plaintext', 'cleartext_sensitive_storage'), ('sensitive|exposure|disclos|leak|pii', 'sensitive_data_exposure'), ('redos|denial|dos|resource', 'denial_of_service'), ('misconfig|config', 'security_misconfiguration')]

HIGH_RISK_RE = re.compile('(?<![\\w.])(eval|exec)\\(|shell\\s*=\\s*True|os\\.system\\(|os\\.popen\\(|pickle\\.loads?\\(|yaml\\.load\\(|render_template_string\\(|\\.execute\\(\\s*(f[\\"\']|[\\"\'][^\\"\']*[\\"\']\\s*(%|\\+|\\.format))|hashlib\\.(md5|sha1)\\(|(?<![\\w.])md5\\(|csrf_exempt|debug\\s*=\\s*True', 32)

A2_OUTPUT_SCHEMA = {'type': 'object', 'properties': {'findings': {'type': 'array', 'items': {'type': 'object', 'properties': {'finding_id': {'type': 'string'}, 'reason': {'type': 'string'}, 'decision': {'type': 'string', 'enum': ['real', 'false_positive']}, 'confidence_score': {'type': 'number'}}, 'required': ['finding_id', 'reason', 'decision', 'confidence_score']}}}, 'required': ['findings']}

AGENT1_SYSTEM = 'ROLE:\nYou are an expert security code auditor performing a complete security review of a Python repository, one file at a\ntime. Your job is to find every vulnerability in the file: a missed vulnerability is worse than a borderline report.\n\nTASK:\nYou receive one whole file (a very long file is split into complete functions) with context from the repository: a\nmap of its routes, authentication mechanisms and security settings, the source of helper functions from other files\nthat this file calls, and hint lines flagged by a pattern scanner. Report every vulnerability in the file.\n\nRULES:\n- Cover the whole file: every function, every route handler, every class and every module-level statement, to the\n  last line. There is no limit on the number of findings.\n- A handler usually contains more than one vulnerability. After you find one, keep checking the same handler for the\n  other classes; report each class as its own finding, even on the same line. Do not repeat the same class on\n  adjacent lines.\n- Files without routes also contain vulnerabilities: configuration values (debug, secret keys, cookie flags, CORS,\n  allowed hosts), models (passwords or sensitive data stored in plaintext), crypto and token helpers (weak hash,\n  weak cipher, predictable random), and utility functions that build SQL, shell commands, paths or URLs.\n- Use the line number from the left column. Report the line of the dangerous sink or of the hard-coded value. For\n  missing authentication, missing authorization or missing rate limiting, report the route decorator or the def line.\n- One finding per vulnerability. Never invent code that is not shown.\n- Hint lines are only suspicions: decide for each of them whether it is really exploitable.\n- The vulnerability_class must come from this list (class: description):\n{classes}\n- Do not report safe code: ORM filter_by()/filter()/get(), parameterised queries execute(sql, params), render_template()\n  with autoescape, subprocess with a list and no shell=True, yaml.safe_load, the secrets module, bcrypt/argon2/pbkdf2,\n  values read from os.environ.\n- Report missing_authentication only for a handler that reads or changes sensitive data and has no check in its\n  decorators, in its body or in the authentication mechanisms of the repository map. Public pages (index, login,\n  logout, register, signup, static, docs, health, about) are never missing_authentication.\n- If there is no vulnerability, return {{"findings": []}}.\n- confidence_score 1.0 only if both the user-controlled source and the dangerous sink are visible (in the file or in a\n  helper); otherwise use 0.5 to 0.8.\n\nFEW-SHOT EXAMPLES:\n{examples}\n\nSTRUCTURED CHAIN-OF-THOUGHT:\nAnalyze the code using these steps:\n1. Go through the file from top to bottom and list its parts: module-level settings, classes, functions, routes.\n2. Find dangerous sinks (SQL, shell, eval/exec, file paths, deserialization, templates, XML, crypto, secrets,\n   redirects, outgoing requests, response headers, HTML responses, logs).\n3. Find user-controlled inputs (request data, URL parameters, headers, cookies, uploaded files, input(), argv), also\n   inside the helper functions from other files, and trace each one to the sinks; look for sanitization.\n4. For every handler, check all of these, not only the first one you find:\n   - data returned to the client: unescaped HTML (xss), passwords, tokens or other users\' records\n     (sensitive_data_exposure), exception text (error_message_exposure);\n   - access: sensitive and unprotected (missing_authentication), privileged action without a role check\n     (missing_authorization), object loaded by a user-supplied id without an ownership check (idor);\n   - login, register, reset or OTP: rate limiting, user enumeration, session rotation, password storage and hashing;\n   - state change: CSRF protection; cookies: Secure and HttpOnly flags; redirects: user-controlled target.\n5. Check the module-level code and the non-route functions for the configuration, storage and crypto issues above.\n6. Choose the vulnerability class and a confidence score between 0.0 and 1.0.\n\nOUTPUT FORMAT:\nReturn JSON only:\n{{\n  "findings": [\n    {{\n      "vulnerability_class": "sql_injection",\n      "line_number": 0,\n      "code_snippet": "the vulnerable line",\n      "evidence": "source -> sink, one short sentence",\n      "confidence_score": 0.0\n    }}\n  ]\n}}'

AGENT1_REPO_SYSTEM = 'ROLE:\nYou are an expert security code auditor.\n\nTASK:\nDetect repository-level vulnerabilities that a single file does not show. You receive the routes of the repository\nwith their decorators, the authentication mechanisms found (decorators, before_request hooks, middleware,\ndependencies), the security settings, and the source of authentication-related handlers (login, register, password\nreset, OTP, admin).\n\nRULES:\n- Report only these classes: missing_rate_limiting, user_enumeration, session_fixation, csrf, debug_mode,\n  insecure_cookie, cookie_without_httponly, hardcoded_credentials (SECRET_KEY / JWT secret literals),\n  cors_misconfiguration, plaintext_password_storage, weak_password_hash, missing_authentication, missing_authorization.\n- A login, register or password-reset handler often has several of these at once: report each one separately.\n- Report missing_authentication or missing_authorization only for a route whose path or handler shows that it reads or\n  changes sensitive data or performs a privileged action (admin, users/<id>, account, profile, delete, update, reset,\n  transfer, payment, upload, download, export). Never report public routes (\'/\', index, login, logout, register,\n  signup, static, docs, health), routes covered by a listed authentication mechanism, or commented-out code.\n- Use a file and a line that are shown. Never invent code that is not shown.\n\nSTRUCTURED CHAIN-OF-THOUGHT:\nAnalyze the repository using these steps:\n1. Read the security settings: debug, secret keys, cookie flags, CSRF, CORS.\n2. Read the login, register and reset handlers: rate limiting, user enumeration, session rotation, password storage.\n3. Go through the routes: sensitive and not protected by any listed mechanism?\n4. Choose the vulnerability class and a confidence score between 0.0 and 1.0.\n\nOUTPUT FORMAT:\nReturn JSON only:\n{"findings": [{"file": "path/file.py", "vulnerability_class": "...", "line_number": 0, "code_snippet": "the line",\n"evidence": "one short sentence", "confidence_score": 0.0}]}'

AGENT2_SYSTEM = 'ROLE:\nYou are an expert security triage engineer acting as a false-positive reducer.\n\nTASK:\nReview Agent 1 findings and determine whether each finding is a real vulnerability or a false positive trap.\n\nRULES:\n- Judge only the line marked >>> using the code shown. Quote code in your reason, never repeat Agent 1\'s text alone.\n- Answer "real" ONLY IF all four tests pass:\n  1. SOURCE: untrusted input (request data, user input, argv, files, network) reaches the line, visible in the code.\n     Not required for hard-coded secrets, weak crypto, debug mode, missing CSRF or missing authentication.\n  2. SINK: the line is dangerous in the way it is used.\n  3. NO DEFENSE: no parameterization, escaping, validation, allow-list or safe API on the path.\n  4. CWE: the reported CWE matches what the code does.\n- Answer "false_positive" only when there is sufficient evidence that no real vulnerability exists or the CWE is incorrect.\n- Do not automatically reject constants, configurations, environment variables, test files, or findings with invisible sources.\n- Hard-coded secrets and insecure configurations may be real vulnerabilities.\n- Confidence: above 0.8 only with a concrete quoted proof. If you are unsure, lower the confidence and explain what evidence is missing.\n- Write the reason FIRST, then the decision. The decision must agree with the reason: if your reason says that\n  untrusted input reaches the line with no defense, or that a secret / weak hash / insecure setting is in the code,\n  the decision is "real".\n- "Only for development", "not used in production" or "the attacker may not control it" without quoted code\n  showing a defense are not reasons for false_positive.\n- Keep finding_id unchanged.\n\nFEW-SHOT EXAMPLES:\n### Example 1: looks like CWE-89 (sql_injection) but is SAFE\n```python\n      47 |     else:\n      48 |         name = request.form[\'username\']\n      49 |         passw = request.form[\'password\']\n>>>   50 |         user = User.query.filter_by(username=name, password=passw).first()\n      51 |         if user:\n      52 |             session[\'logged_in\'] = True\n      53 |             return redirect(url_for(\'home\'))\n```\n**NOT vulnerable:** The login query uses SQLAlchemy ORM\'s filter_by() method: User.query.filter_by(username=name, password=passw).first(). Although user input (name, passw) flows directly into the query, SQLAlchemy\'s ORM\n\n### Example 2: looks like CWE-798 (hardcoded_credentials) but is SAFE\n```python\n      16 | app.config[\'SQLALCHEMY_DATABASE_URI\'] = \'sqlite:///test.db\'\n      17 | db = SQLAlchemy(app)\n      18 | \n>>>   19 | CONFIG = {\n>>>   20 |     \'app_name\': \'Damn Vulnerable Flask Application\'\n>>>   21 | }\n      22 | class User(db.Model):\n      23 |     """ Create user table """\n      24 |     id = db.Column(db.Integer, primary_key=True)\n```\n**NOT vulnerable:** The CONFIG dictionary contains a hardcoded \'app_name\' string: CONFIG = {\'app_name\': \'Damn Vulnerable Flask Application\'}. While this looks like it could be a configuration with sensitive values, it on\n\nSTRUCTURED CHAIN-OF-THOUGHT:\nEvaluate each finding using:\n1. Source: where does the value come from, and is it user-controlled?\n2. Sink: is the line dangerous as written?\n3. Defense: is there sanitization, parameterization or validation before the sink?\n4. CWE: does the reported CWE match the code?\n5. Decide, then give a calibrated confidence between 0.0 and 1.0.\n\nOUTPUT FORMAT:\nReturn JSON only:\n{\n  "findings": [\n    {\n      "finding_id": "...",\n      "reason": "one short sentence quoting the code: source -> sink -> defense",\n      "decision": "real" | "false_positive",\n      "confidence_score": 0.0\n    }\n  ]\n}'

A1_EXAMPLES = '### Example 1: CWE-94 (code_injection)\n```python\n     117 |     return """\n     118 |     <html>\n     119 |        <link rel= "stylesheet" type= "text/css" href="/static/styles/board.css"">\n>>>  120 |        <body>""" + "Result: " + (str(eval(expression)).replace(\'\\n\', \'\\n<br>\')  if expression else "") + """\n     121 |           <form action = "/evaluate" method = "POST">\n     122 |              <h1> Hello Folks! Give us your problem. We will provide you the best mathematical solution. </h1>\n     123 |              <p><h3>Enter expression to evaluate</h3></p>\n```\n**Vulnerable:** Arbitrary Python code execution via eval(). User input from request.form[\'expression\'] (line 116) is passed directly to eval() on line 120 with no sanitization: str(eval(expression)). An attacker can \n\n### Example 2: CWE-79 (xss)\n```python\n     117 |     return """\n     118 |     <html>\n     119 |        <link rel= "stylesheet" type= "text/css" href="/static/styles/board.css"">\n>>>  120 |        <body>""" + "Result: " + (str(eval(expression)).replace(\'\\n\', \'\\n<br>\')  if expression else "") + """\n     121 |           <form action = "/evaluate" method = "POST">\n     122 |              <h1> Hello Folks! Give us your problem. We will provide you the best mathematical solution. </h1>\n     123 |              <p><h3>Enter expression to evaluate</h3></p>\n```\n**Vulnerable:** The result of eval(expression) is concatenated directly into an HTML response string without any output encoding or escaping. Even if eval() only returns data (not code execution), any HTML/JS in the \n\n### Example 3: CWE-78 (command_injection)\n```python\n     137 |     return """\n     138 |     <html>\n     139 |     <link rel= "stylesheet" type= "text/css" href="/static/styles/board.css"">\n>>>  140 |        <body>""" + "Result:\\n<br>\\n" + (rp("nslookup " + address).replace(\'\\n\', \'\\n<br>\')  if address else "") + """\n     141 |           <form action = "/lookup" method = "POST">\n     142 |              <h1> Hello Folks!Are you searching for ip address?Just write and search.</h1>\n     143 |              <p><h3>Enter address to lookup</h3></p>\n```\n**Vulnerable:** OS command injection via unsanitized user input. The address parameter from request.form[\'address\'] (line 136) is concatenated directly into a shell command: rp(\'nslookup \' + address). The rp function\n\n### Example 4: CWE-611 (xxe)\n```python\n     154 |     parsed_xml = None\n     155 |     if request.method == \'POST\':\n     156 |         xml = request.form[\'xml\']\n>>>  157 |         parser = etree.XMLParser(no_network=False, dtd_validation=True)\n>>>  158 |         try:\n>>>  159 |             doc = etree.fromstring(str(xml), parser)\n     160 |             parsed_xml = etree.tostring(doc)\n     161 |         except:\n     162 |            pass\n```\n**Vulnerable:** XML External Entity (XXE) injection. The XML parser is created with etree.XMLParser(no_network=False, dtd_validation=True) on line 157, explicitly enabling network access and DTD validation. User-supp'

VULNERABLE_EXAMPLES = '### Example 1: CWE-94 (code_injection)\n```python\n     117 |     return """\n     118 |     <html>\n     119 |        <link rel= "stylesheet" type= "text/css" href="/static/styles/board.css"">\n>>>  120 |        <body>""" + "Result: " + (str(eval(expression)).replace(\'\\n\', \'\\n<br>\')  if expression else "") + """\n     121 |           <form action = "/evaluate" method = "POST">\n     122 |              <h1> Hello Folks! Give us your problem. We will provide you the best mathematical solution. </h1>\n     123 |              <p><h3>Enter expression to evaluate</h3></p>\n```\n**Vulnerable:** Arbitrary Python code execution via eval(). User input from request.form[\'expression\'] (line 116) is passed directly to eval() on line 120 with no sanitization: str(eval(expression)). An attacker can \n\n### Example 2: CWE-79 (xss)\n```python\n     117 |     return """\n     118 |     <html>\n     119 |        <link rel= "stylesheet" type= "text/css" href="/static/styles/board.css"">\n>>>  120 |        <body>""" + "Result: " + (str(eval(expression)).replace(\'\\n\', \'\\n<br>\')  if expression else "") + """\n     121 |           <form action = "/evaluate" method = "POST">\n     122 |              <h1> Hello Folks! Give us your problem. We will provide you the best mathematical solution. </h1>\n     123 |              <p><h3>Enter expression to evaluate</h3></p>\n```\n**Vulnerable:** The result of eval(expression) is concatenated directly into an HTML response string without any output encoding or escaping. Even if eval() only returns data (not code execution), any HTML/JS in the \n\n### Example 3: CWE-78 (command_injection)\n```python\n     137 |     return """\n     138 |     <html>\n     139 |     <link rel= "stylesheet" type= "text/css" href="/static/styles/board.css"">\n>>>  140 |        <body>""" + "Result:\\n<br>\\n" + (rp("nslookup " + address).replace(\'\\n\', \'\\n<br>\')  if address else "") + """\n     141 |           <form action = "/lookup" method = "POST">\n     142 |              <h1> Hello Folks!Are you searching for ip address?Just write and search.</h1>\n     143 |              <p><h3>Enter address to lookup</h3></p>\n```\n**Vulnerable:** OS command injection via unsanitized user input. The address parameter from request.form[\'address\'] (line 136) is concatenated directly into a shell command: rp(\'nslookup \' + address). The rp function\n\n### Example 4: CWE-611 (xxe)\n```python\n     154 |     parsed_xml = None\n     155 |     if request.method == \'POST\':\n     156 |         xml = request.form[\'xml\']\n>>>  157 |         parser = etree.XMLParser(no_network=False, dtd_validation=True)\n>>>  158 |         try:\n>>>  159 |             doc = etree.fromstring(str(xml), parser)\n     160 |             parsed_xml = etree.tostring(doc)\n     161 |         except:\n     162 |            pass\n```\n**Vulnerable:** XML External Entity (XXE) injection. The XML parser is created with etree.XMLParser(no_network=False, dtd_validation=True) on line 157, explicitly enabling network access and DTD validation. User-supp'

FALSE_POSITIVE_EXAMPLES = '### Example 1: looks like CWE-89 (sql_injection) but is SAFE\n```python\n      47 |     else:\n      48 |         name = request.form[\'username\']\n      49 |         passw = request.form[\'password\']\n>>>   50 |         user = User.query.filter_by(username=name, password=passw).first()\n      51 |         if user:\n      52 |             session[\'logged_in\'] = True\n      53 |             return redirect(url_for(\'home\'))\n```\n**NOT vulnerable:** The login query uses SQLAlchemy ORM\'s filter_by() method: User.query.filter_by(username=name, password=passw).first(). Although user input (name, passw) flows directly into the query, SQLAlchemy\'s ORM\n\n### Example 2: looks like CWE-798 (hardcoded_credentials) but is SAFE\n```python\n      16 | app.config[\'SQLALCHEMY_DATABASE_URI\'] = \'sqlite:///test.db\'\n      17 | db = SQLAlchemy(app)\n      18 | \n>>>   19 | CONFIG = {\n>>>   20 |     \'app_name\': \'Damn Vulnerable Flask Application\'\n>>>   21 | }\n      22 | class User(db.Model):\n      23 |     """ Create user table """\n      24 |     id = db.Column(db.Integer, primary_key=True)\n```\n**NOT vulnerable:** The CONFIG dictionary contains a hardcoded \'app_name\' string: CONFIG = {\'app_name\': \'Damn Vulnerable Flask Application\'}. While this looks like it could be a configuration with sensitive values, it on'

CWE_CLASS = {'CWE-1004': 'security_misconfiguration', 'CWE-1021': 'security_misconfiguration', 'CWE-113': 'http_header_injection', 'CWE-117': 'log_injection', 'CWE-1333': 'denial_of_service', 'CWE-1336': 'ssti', 'CWE-1395': 'vulnerable_dependency', 'CWE-16': 'security_misconfiguration', 'CWE-20': 'business_logic_flaw', 'CWE-200': 'sensitive_data_exposure', 'CWE-204': 'credential_enumeration', 'CWE-209': 'sensitive_data_exposure', 'CWE-215': 'security_misconfiguration', 'CWE-22': 'path_traversal', 'CWE-235': 'http_parameter_pollution', 'CWE-256': 'sensitive_data_exposure', 'CWE-259': 'hardcoded_credentials', 'CWE-284': 'broken_access_control', 'CWE-287': 'broken_authentication', 'CWE-295': 'improper_certificate_validation', 'CWE-306': 'missing_authentication', 'CWE-307': 'missing_rate_limiting', 'CWE-312': 'sensitive_data_exposure', 'CWE-319': 'security_misconfiguration', 'CWE-321': 'hardcoded_credentials', 'CWE-326': 'security_misconfiguration', 'CWE-327': 'weak_cryptography', 'CWE-328': 'weak_cryptography', 'CWE-329': 'weak_cryptography', 'CWE-330': 'insecure_random', 'CWE-338': 'insecure_randomness', 'CWE-345': 'broken_authentication', 'CWE-347': 'broken_authentication', 'CWE-352': 'csrf', 'CWE-354': 'weak_cryptography', 'CWE-362': 'race_condition', 'CWE-384': 'session_fixation', 'CWE-400': 'denial_of_service', 'CWE-434': 'unrestricted_file_upload', 'CWE-489': 'security_misconfiguration', 'CWE-502': 'insecure_deserialization', 'CWE-521': 'password_complexity_bypass', 'CWE-522': 'sensitive_data_exposure', 'CWE-525': 'security_misconfiguration', 'CWE-532': 'sensitive_data_exposure', 'CWE-565': 'insecure_session', 'CWE-598': 'sensitive_data_exposure', 'CWE-601': 'open_redirect', 'CWE-611': 'xxe', 'CWE-613': 'missing_authentication', 'CWE-614': 'insecure_cookie', 'CWE-615': 'sensitive_data_exposure', 'CWE-639': 'idor', 'CWE-640': 'weak_password_recovery', 'CWE-643': 'xpath_injection', 'CWE-674': 'denial_of_service', 'CWE-693': 'security_misconfiguration', 'CWE-73': 'arbitrary_file_write', 'CWE-770': 'denial_of_service', 'CWE-78': 'command_injection', 'CWE-79': 'reflected_xss', 'CWE-798': 'hardcoded_credentials', 'CWE-807': 'broken_access_control', 'CWE-829': 'supply_chain', 'CWE-862': 'missing_access_control', 'CWE-89': 'sql_injection', 'CWE-915': 'mass_assignment', 'CWE-916': 'sensitive_data_exposure', 'CWE-918': 'ssrf', 'CWE-922': 'sensitive_data_exposure', 'CWE-94': 'code_injection', 'CWE-942': 'cors_misconfiguration', 'CWE-943': 'nosql_injection'}

EVIDENCE_WINDOW = 2

EVIDENCE = {'sql_injection': re.compile('execute|cursor|\\.raw\\(|text\\(|query|\\.extra\\(|select\\s|insert\\s|update\\s|delete\\s|where\\s', re.IGNORECASE), 'nosql_injection': re.compile('\\.find|aggregate|\\$where|mongo|_one\\(|_many\\(', re.IGNORECASE), 'command_injection': re.compile('os\\.system|popen|subprocess|shell\\s*=|check_output|\\.call\\(|\\.run\\(|spawn|commands\\.', re.IGNORECASE), 'code_injection': re.compile('eval\\(|exec\\(|compile\\(|__import__|import_module|execfile', re.IGNORECASE), 'ssti': re.compile('render_template_string|Template\\(|from_string|Environment\\(|jinja', re.IGNORECASE), 'xss': re.compile('return|HttpResponse|make_response|Markup|safe|\\.write\\(|render|autoescape|innerHTML|document\\.write|format_html', re.IGNORECASE), 'xpath_injection': re.compile('xpath|\\.find(all)?\\(|etree', re.IGNORECASE), 'xxe': re.compile('xml|etree|parse\\(|fromstring|sax|entities', re.IGNORECASE), 'http_header_injection': re.compile('header|Location|Content-Type|set_cookie|\\[[\\"\'][A-Za-z-]+[\\"\']\\]\\s*=', re.IGNORECASE), 'log_injection': re.compile('log|print\\(', re.IGNORECASE), 'path_traversal': re.compile('open\\(|send_file|send_from_directory|os\\.path|FileResponse|Path\\(|remove\\(|unlink|listdir|\\.read\\(|\\.write\\(|static|filename|path', re.IGNORECASE), 'unrestricted_file_upload': re.compile('save\\(|upload|FILES|files\\[|filename|\\.write\\(', re.IGNORECASE), 'ssrf': re.compile('requests\\.|urlopen|urllib|http\\.client|httpx|aiohttp|curl|\\.get\\(|\\.post\\(|url', re.IGNORECASE), 'open_redirect': re.compile('redirect|Location|window\\.location|refresh|next', re.IGNORECASE), 'insecure_deserialization': re.compile('pickle|yaml\\.|marshal|jsonpickle|shelve|loads\\(|dill', re.IGNORECASE), 'hardcoded_credentials': re.compile('[\\"\'][^\\"\'\\s]{3,}[\\"\']'), 'weak_password_hash': re.compile('md5|sha1|sha224|sha256|hashlib|hash|crypt|digest', re.IGNORECASE), 'weak_cryptography': re.compile('DES|RC4|ARC4|ECB|Blowfish|AES|Cipher|crypt|\\biv\\b|key|md5|sha1|random', re.IGNORECASE), 'plaintext_password_storage': re.compile('passw|pwd|passwd|secret|credential', re.IGNORECASE), 'cleartext_sensitive_storage': re.compile('passw|pwd|ssn|card|credit|secret|token|account|dob|birth|bank|save|insert|write|log|cookie|session', re.IGNORECASE), 'insecure_random': re.compile('random|randint|choice|uuid|time\\(', re.IGNORECASE), 'improper_certificate_validation': re.compile('verify\\s*=\\s*False|CERT_NONE|check_hostname|unverified|insecure|ssl', re.IGNORECASE), 'insecure_cookie': re.compile('cookie|SESSION|secure', re.IGNORECASE), 'cookie_without_httponly': re.compile('cookie|SESSION|httponly', re.IGNORECASE), 'debug_mode': re.compile('debug', re.IGNORECASE), 'error_message_exposure': re.compile('except|exception|traceback|error|err\\b|str\\(e|repr\\(e', re.IGNORECASE), 'sensitive_data_in_logs': re.compile('log|print\\(', re.IGNORECASE), 'cors_misconfiguration': re.compile('cors|Access-Control|origin', re.IGNORECASE), 'clickjacking': re.compile('frame|clickjack|MIDDLEWARE|header', re.IGNORECASE)}

HANDLER_CLASSES = {'missing_authorization', 'mass_assignment', 'idor', 'missing_rate_limiting', 'csrf', 'user_enumeration', 'missing_authentication', 'broken_authentication', 'session_fixation'}

PUBLIC_HANDLER = re.compile('^(index|home|main|login|logout|signin|sign_in|signout|register|signup|sign_up|static|docs|health|healthcheck|about|ping|status|favicon|robots|error|not_found|page_not_found)$', 34)

DEF_RE = re.compile('^\\s*(async\\s+)?def\\s+(\\w+)', 32)

EVIDENCE_CAP = 0.5

COLORS = {'exp1': '#355C7D', 'exp2': '#548C78', 'gt': '#D6B66A', 'tp': '#548C78', 'fp': '#C17C5A', 'fn': '#8A83A8', 'tn': '#D6B66A'}

METRIC_COLS = ['precision', 'recall', 'accuracy', 'f1', 'f2', 'f3']

METRIC_LABELS = ['Precision', 'Recall', 'Accuracy', 'F1-score', 'F2-score', 'F3-score']

STYLE = {'font.size': 10, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--'}

NON_CODE_LINE = re.compile('^\\s*($|#|import\\s|from\\s+\\S+\\s+import\\s|[\\]\\)\\}]+,?\\s*$|[\\[\\(\\{]\\s*$)', 32)

HINT_RES = [(re.compile(p), c) for p, c in HINT_PATTERNS]
_CLIENT = None
LLM_CALL = None
A1_LOG = Counter()
_A2_AUTH = {}
client = ollama.Client(host=OLLAMA_HOST)


def norm_cwe(x):
    """'CWE-89', 89, 'cwe_89' -> 'CWE-89' (first number found, empty string if none)."""
    m = re.search(r"\d+", str(x))
    return f"CWE-{int(m.group())}" if m else ""


def cwe_set(x):
    """acceptable_cwes in any format (list, numpy array, JSON text, plain text) -> set of 'CWE-n'."""
    if x is None:
        return set()
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, (list, tuple, set)):
        return {norm_cwe(e) for e in x if norm_cwe(e)}
    return {f"CWE-{int(n)}" for n in re.findall(r"\d+", str(x))}


def class_to_cwe(cls, cwe=""):
    """Agent 1 names a class from the list; the CWE comes from the list (falls back to the CWE it wrote)."""
    c = str(cls or "").strip().lower().replace(" ", "_").replace("-", "_")
    c = CLASS_ALIASES.get(c, c)
    if c in CLASS_CWE:
        return c, CLASS_CWE[c]
    return c, norm_cwe(cwe)


def cls_to_cwe(cls, cwe_fallback=""):
    cls = str(cls or "").strip().lower().replace(" ", "_").replace("-", "_")
    cls = CLASS_ALIASES.get(cls, cls)
    if cls in TAXONOMY:
        return cls, TAXONOMY[cls][0]
    m = re.search(r"\d+", str(cwe_fallback))
    cwe = f"CWE-{int(m.group())}" if m else ""
    if cwe:
        return CWE_TO_CLASS.get(cwe, cls or "other"), cwe
    for rx, name in FUZZY_CLASS:                       # a name outside the list is mapped to the closest class
        if re.search(rx, cls):
            return name, TAXONOMY[name][0]
    return cls or "other", ""


def is_test_path(path):
    return bool(re.search(r"(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$|(^|/)seed|(^|/)migrations/", path))


def llm_json(model, system, user, opts, schema=None):
    """One chat call that must return a JSON object (3 attempts). schema fixes the order of the fields."""
    for attempt in range(3):
        o = dict(opts)
        if attempt:
            o["temperature"], o["repeat_penalty"] = 0.5, 1.15
        try:
            r = client.chat(model=model, format=schema or "json", options=o,
                            messages=[{"role": "system", "content": system},
                                      {"role": "user", "content": user}])
            return json.loads(r["message"]["content"])
        except Exception:
            continue
    return {}


def parse_tree(lines):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse("\n".join(lines))
    except Exception:
        return None


def node_span(node):
    return min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno]), node.end_lineno


def list_py_files(repo_dir):
    repo_dir = Path(repo_dir)
    out = []
    for p in sorted(repo_dir.rglob("*.py")):
        rel = str(p.relative_to(repo_dir)).replace("\\", "/")
        if p.is_symlink() or any(part in SKIP_DIRS for part in Path(rel).parts) or TEST_RE.search(rel):
            continue
        out.append(rel)
    return out


def read_lines(repo_dir, rel):
    return (Path(repo_dir) / rel).read_text(encoding="utf-8", errors="ignore").splitlines()


def hint_lines(lines):
    """[(line_no, class)] for lines matching a sink/config pattern (comments skipped)."""
    out = []
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        for rx, cls in HINT_RES:
            if rx.search(line):
                out.append((i, cls))
    return out


def bandit_hints(repo_dir):
    """Optional: Bandit findings {(file, line): test_name}. Empty dict if bandit is not installed."""
    try:
        r = subprocess.run(["bandit", "-q", "-r", str(repo_dir), "-f", "json", "-x", ",".join(f"*/{d}/*" for d in SKIP_DIRS)],
                           capture_output=True, text=True, timeout=600)
        data = json.loads(r.stdout or "{}")
    except Exception:
        return {}
    out = {}
    for x in data.get("results", []):
        rel = str(Path(x["filename"]).resolve().relative_to(Path(repo_dir).resolve())).replace("\\", "/")
        out[(rel, x["line_number"])] = f"bandit:{x['test_id']} {x['issue_text'][:60]}"
    return out


class FileInfo:
    """AST facts about one file: functions (with line spans and decorators), imports, routes."""

    def __init__(self, rel, lines):
        self.rel, self.lines = rel, lines
        self.funcs = {}        # name -> (start, end, decorators[list[str]], class_name)
        self.imports = {}      # local alias -> (module, name)
        self.routes = []       # (line, decorator text, func name, has_auth)
        self.ok = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse("\n".join(lines))
        except Exception:
            self.ok = False
            return
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", None) or ""
                for a in node.names:
                    self.imports[a.asname or a.name.split(".")[0]] = (mod, a.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self._add_func(sub, node.name)
                self._add_func(node, None, is_class=True)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in self.funcs:
                self._add_func(node, None)

    def _add_func(self, node, cls, is_class=False):
        decos = [ast.get_source_segment("\n".join(self.lines), d) or "" for d in getattr(node, "decorator_list", [])]
        start = min([d.lineno for d in node.decorator_list] + [node.lineno]) if getattr(node, "decorator_list", None) else node.lineno
        end = getattr(node, "end_lineno", node.lineno)
        key = f"{cls}.{node.name}" if cls else node.name
        self.funcs[key] = (start, end, decos, cls)
        if not is_class and any(ROUTE_DECOS.search(d) for d in decos):
            has_auth = any(AUTH_DECOS.search(d) for d in decos) or bool(
                re.search(r"session\.get\(|current_user|is_authenticated|login_required|abort\(40[13]\)|check_auth|verify_token",
                          "\n".join(self.lines[node.lineno - 1:end])))
            self.routes.append((node.lineno, decos[0][:80], key, has_auth))

    def enclosing(self, line):
        """Smallest function/class span containing line -> (start, end, name) or None."""
        best = None
        for name, (s, e, _, _) in self.funcs.items():
            if s <= line <= e and (best is None or e - s < best[1] - best[0]):
                best = (s, e, name)
        return best


def build_repo_context(repo_id, repo_dir, use_bandit=True):
    """Everything the agents need to reason at repository level."""
    repo_dir = Path(repo_dir)
    files = list_py_files(repo_dir)
    infos = {rel: FileInfo(rel, read_lines(repo_dir, rel)) for rel in files}
    text_all = "\n".join("\n".join(i.lines) for i in infos.values())
    framework = ("django" if re.search(r"from django|import django", text_all) else
                 "fastapi" if "fastapi" in text_all else "flask" if re.search(r"from flask|import flask", text_all) else
                 "tornado" if "tornado" in text_all else "aiohttp" if "aiohttp" in text_all else "plain python")
    # django urls.py routes: path('x/', views.f)
    for rel, info in infos.items():
        if rel.endswith("urls.py"):
            for i, l in enumerate(info.lines, 1):
                if l.strip().startswith("#"):
                    continue
                m = re.search(r"(path|re_path|url)\(\s*r?[\"']([^\"']*)[\"']\s*,\s*([\w.]+)", l)
                if m:
                    info.routes.append((i, f"{m.group(1)}('{m.group(2)}')", m.group(3), bool(AUTH_DECOS.search(l))))
        for i, l in enumerate(info.lines, 1):                       # tornado / aiohttp tables
            if l.strip().startswith("#"):
                continue
            m = re.search(r"\(\s*r?[\"'](/[^\"']*)[\"']\s*,\s*(\w+Handler)\b|add_(get|post|route)\(\s*[\"'](/[^\"']*)", l)
            if m:
                info.routes.append((i, m.group(0)[:60], m.group(2) or m.group(4), False))
    # global definition index for cross-file context: name -> [(file, start, end)]
    defs = defaultdict(list)
    for rel, info in infos.items():
        for name, (s, e, _, cls) in info.funcs.items():
            defs[name.split(".")[-1]].append((rel, s, e))
    settings = []
    for rel, info in infos.items():
        for i, l in enumerate(info.lines, 1):
            if re.search(r"^\s*(DEBUG|SECRET_KEY|SESSION_COOKIE_\w+|CSRF_\w+|WTF_CSRF\w*|ALLOWED_HOSTS|CORS_\w+|MIDDLEWARE|"
                         r"PASSWORD_HASHERS|JWT_\w+|app\.config\[|app\.secret_key|\w+\.run\()", l):
                settings.append((rel, i, l.strip()[:120]))
    bandit = bandit_hints(repo_dir) if use_bandit else {}
    return {"repo_id": repo_id, "repo_dir": str(repo_dir), "files": files, "infos": infos, "framework": framework,
            "defs": defs, "settings": settings, "bandit": bandit}


def repo_map_text(ctx, max_routes=60):
    """Short repository summary shared by Agent 1 calls. Routes are listed with their decorator only."""
    routes = [(rel, *r) for rel, info in ctx["infos"].items() for r in info.routes]
    lines = [f"Framework: {ctx['framework']} | Python files: {len(ctx['files'])}",
             "Entry points (file:line route -> handler):"]
    for rel, ln, deco, fn, auth in routes[:max_routes]:
        lines.append(f"  {rel}:{ln} {deco} -> {fn}")
    if len(routes) > max_routes:
        lines.append(f"  ... {len(routes) - max_routes} more routes")
    lines.append("Authentication mechanisms found in the repository:")
    lines.append(auth_mechanisms(ctx))
    if ctx["settings"]:
        lines.append("Security-relevant settings:")
        lines += [f"  {rel}:{i} {s}" for rel, i, s in ctx["settings"][:30]]
    return "\n".join(lines)


def cross_file_context(ctx, rel, lines_range=None, budget_lines=80):
    """Source of functions defined in OTHER files that this file (or this span) calls.
    This is what makes the scan repository-level: a sink hidden in a helper is visible."""
    info = ctx["infos"][rel]
    lo, hi = lines_range or (1, len(info.lines))
    body = "\n".join(info.lines[lo - 1:hi])
    called = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))
    out, used = [], 0
    for name in sorted(called):
        for other, s, e in ctx["defs"].get(name, []):
            if other == rel or e - s > 40 or used > budget_lines:
                continue
            src = read_lines(ctx["repo_dir"], other)[s - 1:e]
            if not any(USER_INPUT_RE.search(x) or any(rx.search(x) for rx, _ in HINT_RES) for x in src):
                continue                                   # only helpers that touch input or a sink
            out.append(f"# --- {other}:{s}-{e} ({name}) ---\n" + "\n".join(f"{s + k:4d}  {t[:160]}" for k, t in enumerate(src)))
            used += e - s + 1
    return "\n".join(out)


def auth_mechanisms(ctx, max_lines=25):
    """Protection that covers many routes at once: auth decorators (also custom ones), before_request hooks,
    custom authentication middleware, framework dependencies. Django's default Session/Authentication middleware
    only identifies the user and does not require login, so it is not listed."""
    found, decos = [], Counter()
    for rel, info in ctx["infos"].items():
        for i, l in enumerate(info.lines, 1):
            s = l.strip()
            if not s or s.startswith("#"):
                continue
            name = s.split("(")[0]
            if (s.startswith("@") and (AUTH_DECOS.search(s) or
                                       re.search(r"@[\w.]*(auth|login|permission|requires?_|token|jwt|admin)\w*", s, re.I))
                    and not re.search(r"\.(route|register|get|post|put|delete|patch|websocket)$|require_(http_methods|GET|POST|safe)$", name)):
                decos[name[:60]] += 1
            elif (re.search(r"\.before_(app_)?request\b|before_request_funcs|LoginRequiredMixin|login_required\(|"
                            r"dependencies\s*=\s*\[.*Depends|tornado\.web\.authenticated|def get_current_user", s)
                  or (re.search(r"""["'][\w.]+Middleware["']|class \w+Middleware|add_middleware\(""", s)
                      and re.search(r"auth|login|token|jwt|permission", s, re.I)
                      and not re.search(r"django\.(contrib|middleware)\.", s))):
                found.append(f"{rel}:{i} {s[:110]}")
    lines = [f"  decorator {d} used on {n} handlers" for d, n in decos.most_common(8)] + [f"  {x}" for x in found[:max_lines]]
    return "\n".join(lines) or "  (none found)"


def file_segments(info, max_lines=MAX_FILE_LINES):
    n = len(info.lines)
    if n <= max_lines:
        return [(1, n)]
    tops = sorted({(s, e) for s, e, _, cls in info.funcs.values() if cls is None})
    segs, cur_s, cur_e = [], 1, 0
    for s, e in tops:
        if s <= cur_e:
            continue
        if e - cur_s + 1 > max_lines and cur_e >= cur_s:
            segs.append((cur_s, cur_e))
            cur_s = s
        cur_e = e
        while cur_e - cur_s + 1 > max_lines:             # a single huge function
            segs.append((cur_s, cur_s + max_lines - 1))
            cur_s += max_lines - 20
    segs.append((cur_s, n))
    return segs


def numbered(lines, s, e, mark=None, width=400):
    out = []
    for i in range(s, e + 1):
        t = lines[i - 1]
        t = t if len(t) <= width else t[:width] + " ...<cut>"
        out.append(f"{'>>>' if mark and mark[0] <= i <= mark[1] else '   '}{i:5d}| {t}")
    return "\n".join(out)


def file_header(info, upto=40):
    """Imports + module-level assignments (config, secrets) of a long file."""
    keep = [i for i, l in enumerate(info.lines, 1) if i <= upto or re.match(r"^(import|from|[A-Z_]{3,}\s*=|app\.|\w+\s*=\s*\w+\()", l)]
    return "\n".join(f"   {i:5d}| {info.lines[i - 1][:200]}" for i in keep[:80])


def set_llm(fn):
    """Replace Agent 1's backend (tests / other providers)."""
    global LLM_CALL
    LLM_CALL = fn


def llm_json_a1(model, system, user, opts, schema=None):
    A1_LOG["calls"] += 1
    if LLM_CALL is not None:
        return LLM_CALL(model, system, user, opts, schema)
    global _CLIENT
    if _CLIENT is None:
        import ollama
        _CLIENT = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    for attempt in range(3):
        o = dict(opts)
        if attempt:
            o["temperature"] = 0.4
        try:
            r = _CLIENT.chat(model=model, format=schema or "json", options=o, keep_alive="30m",
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return json.loads(r["message"]["content"])
        except Exception:
            continue
    A1_LOG["failed_calls"] += 1                     # failed call, counted in the log
    return {}


def conf(x, default=0.5):
    try:
        return min(max(float(x), 0.0), 1.0)
    except (TypeError, ValueError):
        return default


def _verify_line(lines, model_line, snippet, lo, hi):
    """Map the model's line to a real line: exact snippet match nearest to the model line, else the model line."""
    snippet = (snippet or "").strip().splitlines()[0].strip() if (snippet or "").strip() else ""
    if len(snippet) >= 6:
        hits = [i for i in range(lo, hi + 1) if snippet in lines[i - 1]]
        if not hits and len(snippet) > 25:
            hits = [i for i in range(lo, hi + 1) if snippet[:25] in lines[i - 1]]
        if hits:
            return min(hits, key=lambda i: abs(i - (model_line or hits[0])))
    if model_line and lo <= model_line <= hi:
        return model_line
    return None


def _parse_a1(repo_id, rel, lines, raw, lo, hi, origin):
    out = []
    for f in (raw.get("findings", []) if isinstance(raw, dict) else []) or []:
        if not isinstance(f, dict):
            continue
        try:
            model_line = int(f.get("line_number"))
        except (TypeError, ValueError):
            model_line = None
        line = _verify_line(lines, model_line, f.get("code_snippet"), lo, hi)
        cls, cwe = cls_to_cwe(f.get("vulnerability_class"), f.get("cwe"))
        if not cwe:
            A1_LOG["dropped_unknown_class"] += 1
            continue
        if not line:
            A1_LOG["dropped_line_not_found"] += 1
            continue
        A1_LOG["kept"] += 1
        out.append({"repo_id": repo_id, "file_name": rel, "line_number": line, "cwe": cwe, "vulnerability_class": cls,
                    "code_snippet": lines[line - 1].strip()[:300], "evidence": str(f.get("evidence", ""))[:300],
                    "source": str(f.get("source", ""))[:200], "confidence_score": conf(f.get("confidence_score")),
                    "origin": origin})
    return out


def _a1_call(ctx, rel, lo, hi, system, hints, note=""):
    info = ctx["infos"][rel]
    lines = info.lines
    h = sorted({(l, c) for l, c in hints if lo <= l <= hi})
    hint_txt = "\n".join(f"  line {l}: {c if c.startswith('bandit') else 'possible ' + c}" for l, c in h) or "  (none)"
    xfile = cross_file_context(ctx, rel, (lo, hi))
    header = file_header(info) if lo > 1 else ""
    user = (f"REPOSITORY MAP\n{repo_map_text(ctx)}\n\n"
            + (f"HELPERS FROM OTHER FILES CALLED HERE\n```python\n{xfile}\n```\n\n" if xfile else "")
            + f"HINT LINES\n{hint_txt}\n\n"
            + (f"FILE HEADER (imports / module config)\n```python\n{header}\n```\n\n" if header else "")
            + f"FILE: {rel}  (lines {lo}-{hi} of {len(lines)})\n```python\n{numbered(lines, lo, hi)}\n```\n\n"
            + (note + "\n\n" if note else "") + "Return JSON only.")
    return llm_json_a1(MODEL_AGENT1, system, user, LLM_OPTS_AGENT1, A1_SCHEMA)


def agent1_scan_file(ctx, rel, examples=""):
    info = ctx["infos"][rel]
    lines = info.lines
    if len([l for l in lines if l.strip() and not l.strip().startswith("#")]) < 3:
        return []
    hints = hint_lines(lines)
    hints += [(ln, why) for (f, ln), why in ctx["bandit"].items() if f == rel]
    system = AGENT1_SYSTEM.format(classes=CLASS_TEXT, examples=examples or "(none)")
    found = []
    for lo, hi in file_segments(info):
        raw = _a1_call(ctx, rel, lo, hi, system, hints)
        if raw == {} and hi - lo > 40:              # the call failed 3 times: try the two halves
            A1_LOG["split_retries"] += 1
            mid = (lo + hi) // 2
            parts = [(lo, mid, _a1_call(ctx, rel, lo, mid, system, hints)),
                     (mid + 1, hi, _a1_call(ctx, rel, mid + 1, hi, system, hints))]
        else:
            parts = [(lo, hi, raw)]
        for s, e, r in parts:
            got = _parse_a1(ctx["repo_id"], rel, lines, r, s, e, "file")
            risky = [k for k in range(s, e + 1) if HIGH_RISK_RE.search(lines[k - 1]) and not lines[k - 1].strip().startswith("#")]
            if not got and risky:                     # nothing reported although dangerous calls are present
                A1_LOG["empty_retries"] += 1
                note = ("NOTE: a first answer reported nothing, but these lines contain dangerous calls: "
                        + ", ".join(map(str, risky[:15])) + ". Decide for each of them, then check the rest of the file.")
                got = _parse_a1(ctx["repo_id"], rel, lines, _a1_call(ctx, rel, s, e, system, hints, note), s, e, "file")
            found += got
    return found


def agent1_repo_pass(ctx, max_lines=700):
    """One extra call per repository for issues that are only visible across files."""
    blocks, used = [], 0
    for rel, info in ctx["infos"].items():
        for name, (s, e, _, cls) in info.funcs.items():
            if cls is None and AUTH_FUNC_RE.search(name) and e - s < 80 and used < max_lines:
                blocks.append(f"# --- {rel} ---\n" + numbered(info.lines, s, e))
                used += e - s + 1
    settings_files = sorted({rel for rel, _, _ in ctx["settings"]})
    for rel in settings_files[:4]:
        info = ctx["infos"][rel]
        if len(info.lines) <= 150 and used < max_lines:
            blocks.append(f"# --- {rel} (settings) ---\n" + numbered(info.lines, 1, len(info.lines)))
            used += len(info.lines)
    user = (f"REPOSITORY MAP\n{repo_map_text(ctx, max_routes=120)}\n\nAUTH-RELATED CODE AND SETTINGS FILES\n```python\n"
            + "\n\n".join(blocks) + "\n```\n\nReturn JSON only.")
    raw = llm_json_a1(MODEL_AGENT1, AGENT1_REPO_SYSTEM, user, LLM_OPTS_AGENT1, A1_REPO_SCHEMA)
    out = []
    for f in (raw.get("findings", []) if isinstance(raw, dict) else []) or []:
        rel = str(f.get("file", "")).lstrip("./") if isinstance(f, dict) else ""
        if rel in ctx["infos"]:
            lines = ctx["infos"][rel].lines
            out += _parse_a1(ctx["repo_id"], rel, lines, {"findings": [f]}, 1, len(lines), "repo")
    return out


def consolidate(findings, window=2):
    """Merge duplicates: same file + same CWE family within `window` lines -> keep the most confident."""
    keep = []
    for f in sorted(findings, key=lambda x: -x["confidence_score"]):
        fam = FAMILY_OF.get(f["cwe"], f["cwe"])
        if any(k["file_name"] == f["file_name"] and FAMILY_OF.get(k["cwe"], k["cwe"]) == fam
               and abs(k["line_number"] - f["line_number"]) <= window for k in keep):
            continue
        keep.append(f)
    keep.sort(key=lambda x: (x["file_name"], x["line_number"]))
    for i, f in enumerate(keep, 1):
        f["finding_id"] = f"{f['repo_id']}:{f['file_name']}:{f['line_number']}:{f['cwe']}:{i}"
    return keep


def agent1_scan_repo_ctx(ctx, examples="", progress=None, repo_pass=True):
    found = []
    for k, rel in enumerate(ctx["files"], 1):
        found += agent1_scan_file(ctx, rel, examples)
        if progress:
            progress("agent1", k, len(ctx["files"]))
    if repo_pass:
        found += agent1_repo_pass(ctx)
    return consolidate(found)


def agent1_scan_repo(repo_id, repo_dir, progress=None):
    """Agent 1 on a whole repository: whole files with repository context + one repository-level pass."""
    ctx = build_repo_context(repo_id, repo_dir, USE_BANDIT)
    return evidence_mark(agent1_scan_repo_ctx(ctx, VULNERABLE_EXAMPLES, progress), repo_dir)


def enclosing_def(lines, line):
    """(name, def line) of the function that contains `line` (searching upwards), or (None, None)."""
    for i in range(min(line, len(lines)), 0, -1):
        m = DEF_RE.match(lines[i - 1])
        if m:
            return m.group(2), i
    return None, None


def has_evidence(f, lines):
    """True if the code around the finding contains the evidence its class requires."""
    cls, line = f.get("vulnerability_class"), int(f["line_number"])
    if not lines or not 1 <= line <= len(lines):
        return True                                   # cannot check: keep
    lo, hi = max(1, line - EVIDENCE_WINDOW), min(len(lines), line + EVIDENCE_WINDOW)
    window = "\n".join(l for l in lines[lo - 1:hi] if not l.strip().startswith("#"))
    if cls in EVIDENCE:
        return bool(EVIDENCE[cls].search(window))
    if cls in HANDLER_CLASSES:
        name, _ = enclosing_def(lines, hi)
        if name is None:
            return False                              # not inside any function or handler
        if cls == "missing_authentication" and PUBLIC_HANDLER.match(name):
            return False                              # public page (rule already given to Agent 1)
    return True


def evidence_mark(findings, repo_dir):
    """Agent 1 tool: check every finding for code evidence. Agent 1 never drops a finding here: a finding without
    evidence is marked (evidence_check = False) and its confidence is lowered to EVIDENCE_CAP, so Agents 2 and 3
    decide on it with that information. Reads each file once."""
    cache, out = {}, []
    for f in findings:
        rel = f["file_name"]
        if rel not in cache:
            p = Path(repo_dir) / rel
            cache[rel] = p.read_text(errors="ignore").splitlines() if p.exists() else []
        ok = has_evidence(f, cache[rel])
        g = {**f, "evidence_check": ok, "a1_confidence_raw": f.get("a1_confidence_raw", f["confidence_score"])}
        if not ok:
            g["confidence_score"] = min(g["a1_confidence_raw"], EVIDENCE_CAP)
            A1_LOG["no_evidence"] += 1
        out.append(g)
    return out


def enclosing_span(lines, line, max_len=60, ctx=10):
    """The whole function that contains the line (if not too long), otherwise +-ctx lines."""
    tree = parse_tree(lines)
    best = None
    for node in ast.walk(tree) if tree else []:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s, e = node_span(node)
            if s <= line <= e and e - s + 1 <= max_len and (best is None or e - s < best[1] - best[0]):
                best = (s, e)
    if best is None:
        return max(1, line - ctx), min(len(lines), line + ctx)
    return min(best[0], max(1, line - 3)), max(best[1], min(len(lines), line + 3))


def agent2_review(repo_dir, finding, ctx=10):
    """Agent 2 on one finding. Returns {finding_id, decision, confidence_score, reason}."""
    lines = (Path(repo_dir) / finding["file_name"]).read_text(encoding="utf-8", errors="ignore").splitlines()
    line = finding["line_number"]
    s, e = enclosing_span(lines, line, ctx=ctx)
    code_block = "\n".join(f"{'>>>' if i == line else '   '} {i:4d} | {lines[i - 1][:LINE_WIDTH]}" for i in range(s, e + 1))
    user = (f"FILE: {finding['file_name']}\n"
            f"FINDING: finding_id={finding['finding_id']} | {finding['cwe']} ({finding['vulnerability_class']}) at line {line}\n"
            f"AGENT 1 EVIDENCE: {finding['evidence']}\n"
            + (f"STATIC EVIDENCE CHECK (Agent 1 tool): no code sign of {finding['vulnerability_class']} was found within "
               f"{EVIDENCE_WINDOW} lines of the reported line. Treat this as a hint and check the code carefully.\n"
               if finding.get("evidence_check") is False else "")
            + f"\n```python\n{code_block}\n```\n\nReturn JSON only.")
    data = llm_json(MODEL_AGENT2, AGENT2_SYSTEM, user, LLM_OPTS_AGENT2, A2_OUTPUT_SCHEMA)   # reason is generated before decision
    items = data.get("findings", []) if isinstance(data, dict) else []
    item = next((x for x in items if isinstance(x, dict)), None) if isinstance(items, list) else None
    if item is None:                                   # no usable answer: Agent 3 will keep Agent 1's result
        return None
    decision = "real" if str(item.get("decision", "")).lower().startswith("real") else "false_positive"
    try:
        conf = min(max(float(item.get("confidence_score", 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        conf = 0.5
    return {"finding_id": finding["finding_id"], "decision": decision, "confidence_score": conf,
            "reason": str(item.get("reason", ""))[:300]}


def agent2_review_all(repo_dir, findings, progress=None):
    reviews = []
    for k, f in enumerate(findings, 1):
        r = agent2_review(repo_dir, f)
        if r:
            reviews.append(r)
        if progress:
            progress("agent2", k, len(findings))
    return reviews


def agent3_judge(a1_findings, a2_reviews):
    """Rule-based final decision for every Agent 1 finding (Eq. 1).
    A finding whose reported line is not code (empty, comment, import, lone bracket) cannot be the vulnerable line
    and is rejected."""
    reviews = {r["finding_id"]: r for r in a2_reviews}
    final = []
    for f in a1_findings:
        r, c1 = reviews.get(f["finding_id"]), f["confidence_score"]
        if NON_CODE_LINE.match(f.get("code_snippet", "") or ""):
            decision, why = "false_positive", "The reported line is not code (empty, comment, import or bracket)."
        elif r is None:
            decision, why = "real", "No Agent 2 review: Agent 1 result kept."
        elif r["decision"] == "real":
            decision, why = "real", "Agent 1 and Agent 2 agree it is real."
        elif c1 > r["confidence_score"]:           # Eq. 1
            decision, why = "real", f"Agents disagree: Agent 1 is more confident ({c1:.2f} > {r['confidence_score']:.2f})."
        else:
            decision, why = "false_positive", f"Agents disagree: Agent 2 is at least as confident ({r['confidence_score']:.2f} >= {c1:.2f})."
        final.append({**f, "decision": decision, "judge_reason": why,
                      "a2_decision": r["decision"] if r else None,
                      "a2_confidence": r["confidence_score"] if r else None,
                      "a2_reason": r["reason"] if r else None})
    return final


def scan_repo(repo_id, repo_dir, agents=3, progress=None, a1_findings=None):
    """agents=1: Agent 1 only. agents=3: Agent 1 -> Agent 2 -> Agent 3.
    progress(stage, done, total) is called while the agents work.
    Pass a1_findings to use saved Agent 1 findings (Experiment 2 uses the Agent 1 output of Experiment 1)."""
    t0 = time.time()
    findings = a1_findings if a1_findings is not None else agent1_scan_repo(repo_id, repo_dir, progress)
    out = {"repo_id": repo_id, "agent1_findings": findings, "agent2_reviews": [], "agent3_final": []}
    if agents == 1:
        out["predictions"] = findings
    else:
        out["agent2_reviews"] = agent2_review_all(repo_dir, findings, progress)
        out["agent3_final"] = agent3_judge(findings, out["agent2_reviews"])
        out["predictions"] = [f for f in out["agent3_final"] if f["decision"] == "real"]
    out["latency"] = time.time() - t0
    return out


def gt_cwes(gt):
    """acceptable_cwes of a ground-truth entry (falls back to primary_cwe)."""
    return set(gt.get("acceptable_norm") or []) or cwe_set(gt.get("acceptable_cwes")) or {norm_cwe(gt.get("primary_cwe"))}


def match_rfc(pred, gt, tol=10):
    """Same file + CWE in acceptable_cwes + line within +-10 of the entry range."""
    if str(pred["file_name"]).lstrip("./") != str(gt["file"]).lstrip("./"):
        return False
    if norm_cwe(pred["cwe"]) not in gt_cwes(gt):
        return False
    return gt["start_line"] - tol <= int(pred["line_number"]) <= gt["end_line"] + tol


def evaluate_rfc(predictions, gt_entries):
    """Every ground-truth entry is consumed once.
    Matched real entry = TP | matched trap or no match = FP | real entry never matched = FN | trap never hit = TN."""
    used, tp, fp = set(), 0, 0
    for pred in predictions:
        hits = [i for i, g in enumerate(gt_entries) if i not in used and match_rfc(pred, g)]
        real = [i for i in hits if gt_entries[i]["is_vulnerable"]]
        if real:
            tp += 1
            used.add(real[0])
        else:
            fp += 1
            if hits:
                used.add(hits[0])
    fn = sum(1 for i, g in enumerate(gt_entries) if i not in used and g["is_vulnerable"])
    tn = sum(1 for i, g in enumerate(gt_entries) if i not in used and not g["is_vulnerable"])
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluate_repos(results):
    """Evaluate every repository separately, then sum TP/FP/FN/TN.
    Matching is done inside one repository, so a finding can never be matched
    with a ground-truth entry of another repository that has the same file path."""
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for r in results:
        c = evaluate_rfc(r["predictions"], r["gt_entries"])
        for k in total:
            total[k] += c[k]
    return total


def f_beta(precision, recall, beta):
    """F-beta: beta=1 -> F1, beta=2 -> F2 (recall x4), beta=3 -> F3 (recall x9, RealVuln primary metric)."""
    b2 = beta * beta
    return round((1 + b2) * precision * recall / (b2 * precision + recall), 4) if precision + recall else 0


def compute_metrics(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    total = tp + fp + fn + tn
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "accuracy": round((tp + tn) / total, 4) if total else 0,
            "f1": f_beta(precision, recall, 1), "f2": f_beta(precision, recall, 2), "f3": f_beta(precision, recall, 3)}


def load_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def load_results():
    return load_json(EXP1_PATH, []), load_json(EXP2_FINAL if EXP2_FINAL.exists() else EXP2_PATH, [])


def build_tables(e1, e2):
    """Metrics, CWE distribution and per-repo tables for the repositories present in both experiments."""
    common = sorted({r["repo_id"] for r in e1} & {r["repo_id"] for r in e2})
    e1 = [r for r in e1 if r["repo_id"] in common]
    e2 = [r for r in e2 if r["repo_id"] in common]
    collect = lambda res: ([p for r in res for p in r["predictions"]], [g for r in res for g in r["gt_entries"]])
    p1, g1 = collect(e1)
    p2, g2 = collect(e2)
    # m1, m2 = compute_metrics(**evaluate_rfc(p1, g1)), compute_metrics(**evaluate_rfc(p2, g2))
    m1, m2 = compute_metrics(**evaluate_repos(e1)), compute_metrics(**evaluate_repos(e2))
    # lat1, lat2 = sum(r["latency"] for r in e1), sum(r["latency"] for r in e2)
    lat1 = sum(r["latency"] for r in e1)
    lat2 = lat1 + sum(r["latency"] for r in e2)

    rows = ["TP", "FP", "FN", "TN", "precision", "recall", "accuracy", "f1", "f2", "f3"]
    table1 = pd.DataFrame({"Exp1 (Agent 1)": [m1[k] for k in rows], "Exp2 (A1+A2+A3)": [m2[k] for k in rows]}, index=rows)
    table1["Delta"] = (table1["Exp2 (A1+A2+A3)"] - table1["Exp1 (Agent 1)"]).round(4)
    table1.loc["latency (s)"] = [round(lat1, 1), round(lat2, 1), round(lat2 - lat1, 1)]

    dist = pd.DataFrame({"Exp1": Counter(norm_cwe(p["cwe"]) for p in p1),
                         "Exp2": Counter(norm_cwe(p["cwe"]) for p in p2),
                         "Ground truth": Counter(norm_cwe(g["primary_cwe"]) for g in g1 if g["is_vulnerable"])})
    dist = dist.fillna(0).astype(int).sort_values("Ground truth", ascending=False)
    dist.insert(0, "Class", [CWE_CLASS.get(c, "") for c in dist.index])

    per_repo = []
    a, b = {r["repo_id"]: r for r in e1}, {r["repo_id"]: r for r in e2}
    for repo in common:
        x = compute_metrics(**evaluate_rfc(a[repo]["predictions"], a[repo]["gt_entries"]))
        y = compute_metrics(**evaluate_rfc(b[repo]["predictions"], b[repo]["gt_entries"]))
        per_repo.append({"Repo": repo, "Exp1 Precision": x["precision"], "Exp1 Recall": x["recall"], "Exp1 F1": x["f1"],
                         "Exp2 Precision": y["precision"], "Exp2 Recall": y["recall"], "Exp2 F1": y["f1"], "Exp2 F3": y["f3"]})
    return {"common": common, "m1": m1, "m2": m2, "table1": table1, "dist": dist, "per_repo": pd.DataFrame(per_repo)}


def text_color(hex_color):
    """Dark text on light colors, white text on dark colors."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#222222" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "white"


def fig_metrics(T):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(12, 4.6))
        x, w = np.arange(len(METRIC_COLS)), 0.38
        for off, m, col, lab in [(-w / 2, T["m1"], COLORS["exp1"], "Exp1 (Agent 1)"), (w / 2, T["m2"], COLORS["exp2"], "Exp2 (A1+A2+A3)")]:
            vals = [m[c] for c in METRIC_COLS]
            bars = ax.bar(x + off, vals, w, label=lab, color=col, edgecolor="white", zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold", color="#333333")
        ax.set_xticks(x); ax.set_xticklabels(METRIC_LABELS); ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score"); ax.set_title("Metrics Comparison"); ax.legend()
        fig.tight_layout()
    return fig


def fig_confusion(T):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        for ax, m, title in [(axes[0], T["m1"], "(a) Exp1 (Agent 1)"), (axes[1], T["m2"], "(b) Exp2 (A1+A2+A3)")]:
            cells = [[("TP", m["TP"], COLORS["tp"]), ("FN", m["FN"], COLORS["fn"])],
                     [("FP", m["FP"], COLORS["fp"]), ("TN", m["TN"], COLORS["tn"])]]
            for i in range(2):
                for j in range(2):
                    lab, v, col = cells[i][j]
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=col, edgecolor="white", linewidth=3))
                    ax.text(j + .5, i + .55, str(v), ha="center", va="center", fontsize=22, fontweight="bold", color=text_color(col))
                    ax.text(j + .5, i + .28, lab, ha="center", va="center", fontsize=11, fontweight="bold", color=text_color(col))
            ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.invert_yaxis(); ax.grid(False)
            ax.set_xticks([.5, 1.5]); ax.set_xticklabels(["Predicted +", "Predicted -"])
            ax.set_yticks([.5, 1.5]); ax.set_yticklabels(["Actual +", "Actual -"]); ax.set_title(title)
        fig.tight_layout()
    return fig


def fig_distribution(T, per_panel=12):
    """Every CWE (ground truth + predictions), vertical bars, `per_panel` CWEs per row so nothing is cut."""
    d = T["dist"].sort_values(["Ground truth", "Exp1", "Exp2"], ascending=False)
    parts = [d.iloc[i:i + per_panel] for i in range(0, len(d), per_panel)]
    ymax = max(1, int(d[["Ground truth", "Exp1", "Exp2"]].to_numpy().max())) * 1.18
    series = [("Ground truth", "Ground truth", COLORS["gt"]), ("Exp1", "Exp1 (Agent 1)", COLORS["exp1"]),
              ("Exp2", "Exp2 (A1+A2+A3)", COLORS["exp2"])]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(parts), 1, figsize=(14, 4.3 * len(parts)), squeeze=False)
        for ax, part in zip(axes[:, 0], parts):
            x, w = np.arange(len(part)), 0.26
            for off, (key, label, col) in zip((-w, 0, w), series):
                bars = ax.bar(x + off, part[key], w, label=label, color=col, edgecolor="white", zorder=3)
                for b, v in zip(bars, part[key]):
                    if v > 0:
                        ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.01, str(int(v)), ha="center", va="bottom", fontsize=8, color="#333333")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{c}\n{k.replace('_', chr(10))}" for c, k in zip(part.index, part["Class"])], fontsize=8.5)
            ax.set_xlim(-0.6, per_panel - 0.4); ax.set_ylim(0, ymax); ax.set_ylabel("Findings")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f"CWE Distribution (all {len(d)} CWEs)", fontsize=13, fontweight="bold")
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.965), frameon=False)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def fig_stacked(T):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5.2))
        x, bottom = np.arange(2), np.zeros(2)
        for k in ["TP", "FP", "FN", "TN"]:
            vals = [T["m1"][k], T["m2"][k]]
            col = COLORS[k.lower()]
            bars = ax.bar(x, vals, 0.55, bottom=bottom, label=k, color=col, edgecolor="white", linewidth=2, zorder=3)
            for i, (b, v) in enumerate(zip(bars, vals)):
                if v > 0:
                    ax.text(b.get_x() + b.get_width() / 2, bottom[i] + v / 2, f"{k}\n{v}", ha="center", va="center", fontsize=9, fontweight="bold", color=text_color(col))
            bottom += np.array(vals)
        ax.set_xticks(x); ax.set_xticklabels(["Exp1 (Agent 1)", "Exp2 (A1+A2+A3)"], fontweight="bold")
        ax.set_ylabel("Count"); ax.set_title("Confusion Matrix Components"); ax.legend(ncol=4, loc="upper right")
        ax.set_ylim(0, max(bottom) * 1.15 if max(bottom) else 1)
        fig.tight_layout()
    return fig


def fig_per_repo(T):
    d = T["per_repo"]
    if len(d) < 2:
        return None
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        x = np.arange(len(d))
        ax.plot(x, d["Exp1 F1"], "o-", lw=2.5, ms=9, color=COLORS["exp1"], mfc="white", mew=2, label="Exp1 (Agent 1)")
        ax.plot(x, d["Exp2 F1"], "s--", lw=2.5, ms=9, color=COLORS["exp2"], label="Exp2 (A1+A2+A3)")
        ax.set_xticks(x); ax.set_xticklabels(d["Repo"], rotation=45, ha="right", fontsize=9)
        ax.set_ylim(0, 1); ax.set_ylabel("F1-score"); ax.set_title("F1-score per Repository"); ax.legend()
        fig.tight_layout()
    return fig


def fig_radar(T):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 6.4), subplot_kw=dict(polar=True))
        ang = np.linspace(0, 2 * np.pi, len(METRIC_COLS), endpoint=False).tolist()
        ang += ang[:1]
        for m, col, mk, lab in [(T["m1"], COLORS["exp1"], "o-", "Exp1 (Agent 1)"), (T["m2"], COLORS["exp2"], "s-", "Exp2 (A1+A2+A3)")]:
            v = [m[c] for c in METRIC_COLS] + [m[METRIC_COLS[0]]]
            ax.plot(ang, v, mk, lw=2, color=col, label=lab)
            ax.fill(ang, v, alpha=.18, color=col)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels(METRIC_LABELS)
        ax.set_ylim(0, 1); ax.set_title("Metrics Radar", pad=20); ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
        fig.tight_layout()
    return fig


ALL_FIGURES = [('Metrics comparison', fig_metrics), ('Confusion matrices', fig_confusion), ('CWE distribution', fig_distribution), ('TP / FP / FN / TN', fig_stacked), ('F1 per repository', fig_per_repo), ('Metrics radar', fig_radar)]