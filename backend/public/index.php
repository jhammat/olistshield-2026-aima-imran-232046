<?php
declare(strict_types=1);

/**
 * OlistShield 2026 — Mandatory PHP 8.3 REST API Gateway
 * Author: Aima Imran (Roll No. 232046, BSSE 7B, Air University Islamabad)
 *
 * Architecture:
 *   Next.js UI (:3001)  --->  PHP 8.3 REST API (:8001)  --->  Python ML Engine (:5000)
 *
 * Viva Note:
 * - CORS headers are right below (so Next.js frontend can call PHP safely).
 * - All 5 REST API routes are cleanly separated below.
 */

require_once __DIR__ . '/../src/LogisticsHelper.php';

// --- CORS headers so Next.js UI can call the PHP REST API from browser ---
$allowedOrigin = getenv('CORS_ORIGIN') ?: '*';
header("Access-Control-Allow-Origin: {$allowedOrigin}");
header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
header('Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With');
header('Content-Type: application/json; charset=utf-8');
header('X-Powered-By-Stack: OlistShield-PHP-8.3-API');

if ($_SERVER['REQUEST_METHOD'] === 'OPTIONS') {
    http_response_code(204);
    exit;
}

$mlServiceUrl = getenv('ML_SERVICE_URL') ?: 'http://ml-service:5000';
$dataDir = getenv('DATA_DIR') ?: (is_dir(__DIR__ . '/../data') ? __DIR__ . '/../data' : dirname(__DIR__, 2) . '/data');

$requestUri = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';
$method = strtoupper($_SERVER['REQUEST_METHOD'] ?? 'GET');

function sendJson(array $payload, int $statusCode = 200): void
{
    http_response_code($statusCode);
    echo json_encode($payload, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES);
    exit;
}

function readJsonBody(): array
{
    $raw = file_get_contents('php://input');
    if ($raw === false || trim($raw) === '') {
        return [];
    }
    $decoded = json_decode($raw, true);
    return is_array($decoded) ? $decoded : [];
}

// 1. Root Info Route
if ($requestUri === '/' || $requestUri === '/api') {
    sendJson([
        'service'      => 'OlistShield 2026 PHP REST API',
        'author'       => 'Aima Imran (232046, BSSE 7B)',
        'php_version'  => PHP_VERSION,
        'architecture' => 'Next.js UI -> PHP 8.3 REST API -> Python Conformal ML Engine',
        'dataset'      => 'Olist Brazilian E-Commerce Public Dataset (~110,000+ Order Items)',
        'routes'       => ['GET /api/health', 'GET /api/metadata', 'GET /api/dataset', 'POST /api/predict', 'POST /api/predict-batch'],
    ]);
}

// 2. Health Check Route
if ($requestUri === '/api/health' && $method === 'GET') {
    $mlHealth = LogisticsHelper::callMlService($mlServiceUrl, '/api/health', 'GET');
    sendJson([
        'status'        => 'ok',
        'api_runtime'   => 'PHP ' . PHP_VERSION,
        'served_by'     => 'olistshield-php-api',
        'cors_enabled'  => true,
        'ml_connected'  => $mlHealth['ok'],
        'ml_engine'     => $mlHealth['ok'] ? $mlHealth['data'] : ['status' => 'unreachable', 'error' => $mlHealth['error'] ?? ''],
        'timestamp_utc' => gmdate('Y-m-d\TH:i:s\Z'),
    ]);
}

// 3. Metadata & Benchmarks Route
if ($requestUri === '/api/metadata' && $method === 'GET') {
    $mlMeta = LogisticsHelper::callMlService($mlServiceUrl, '/api/metadata', 'GET');
    if (!$mlMeta['ok']) {
        sendJson(['error' => 'Could not load metadata from Python ML engine.', 'details' => $mlMeta['error'] ?? ''], 502);
    }
    $data = $mlMeta['data'];
    $data['api_gateway'] = [
        'language'     => 'PHP ' . PHP_VERSION,
        'cors_enabled' => true,
        'architecture' => 'Next.js UI -> PHP 8.3 REST API -> Python Flask ML Engine',
    ];
    sendJson($data, 200);
}

// 4. Olist Sample Dataset Route (served directly by PHP from data/)
if ($requestUri === '/api/dataset' && $method === 'GET') {
    $sampleFile = rtrim($dataDir, '/\\') . DIRECTORY_SEPARATOR . 'olist_2018_test_sample.csv';
    $rows = LogisticsHelper::readCsv($sampleFile);
    sendJson([
        'dataset'      => 'Olist Brazilian E-Commerce — Untouched Q2–Q3 2018 Future Test Sample',
        'author'       => 'Aima Imran (232046, BSSE 7B)',
        'sample_count' => count($rows),
        'served_by'    => 'olistshield-php-api',
        'records'      => $rows,
    ], 200);
}

// 5. Single-Order Conformal Risk Prediction Route
if ($requestUri === '/api/predict' && $method === 'POST') {
    $body = readJsonBody();
    $features = isset($body['features']) && is_array($body['features']) ? $body['features'] : [];

    $validationErrors = LogisticsHelper::validateOrder($features);
    if (!empty($validationErrors)) {
        sendJson(['error' => 'Order input validation failed in PHP API.', 'validation_errors' => $validationErrors], 422);
    }

    $phpRatios = LogisticsHelper::computeSupplyChainRatios($features);
    $mlResp = LogisticsHelper::callMlService($mlServiceUrl, '/api/predict', 'POST', $body);
    if (!$mlResp['ok']) {
        sendJson(['error' => 'Python ML inference failed.', 'details' => $mlResp['error'] ?? '', 'php_ratios' => $phpRatios], 502);
    }

    $result = $mlResp['data'];
    $result['api_gateway'] = [
        'served_by'         => 'PHP ' . PHP_VERSION . ' REST API',
        'validated_in_php'  => true,
        'php_logistics_audit' => $phpRatios,
    ];
    sendJson($result, 200);
}

// 6. Batch Future 2018 Cohort Audit Route
if ($requestUri === '/api/predict-batch' && $method === 'POST') {
    $body = readJsonBody();
    $mlResp = LogisticsHelper::callMlService($mlServiceUrl, '/api/predict-batch', 'POST', $body);
    if (!$mlResp['ok']) {
        sendJson(['error' => 'Batch inference failed.', 'details' => $mlResp['error'] ?? ''], 502);
    }
    $result = $mlResp['data'];
    $result['served_by'] = 'PHP ' . PHP_VERSION . ' REST API';
    sendJson($result, 200);
}

sendJson(['error' => 'Endpoint not found on OlistShield PHP API.', 'path' => $requestUri], 404);
