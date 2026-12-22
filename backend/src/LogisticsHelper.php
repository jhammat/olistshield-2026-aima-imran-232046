<?php
declare(strict_types=1);

/**
 * LogisticsHelper.php — Helper class for Aima Imran's Mandatory PHP 8.3 REST API
 * - Validates Brazilian e-commerce order inputs
 * - Computes coupled supply-chain & SLA ratios independently in PHP
 * - Reads the Olist 2018 future sample cohort CSV from data/
 * - Proxies live inference requests to the Python ML engine over HTTP/JSON
 */

class LogisticsHelper
{
    public static function computeSupplyChainRatios(array $f): array
    {
        $price        = max((float)($f['price'] ?? 89.9), 1.0);
        $freight      = max((float)($f['freight_value'] ?? 18.5), 0.0);
        $payVal       = max((float)($f['payment_value'] ?? ($price + $freight)), 1.0);
        $installments = max((float)($f['payment_installments'] ?? 2.0), 1.0);

        $weightG  = max((float)($f['product_weight_g'] ?? 700.0), 10.0);
        $lengthCm = max((float)($f['product_length_cm'] ?? 25.0), 1.0);
        $heightCm = max((float)($f['product_height_cm'] ?? 12.0), 1.0);
        $widthCm  = max((float)($f['product_width_cm'] ?? 20.0), 1.0);

        $km        = max((float)($f['haversine_km'] ?? 420.0), 0.0);
        $slaDays   = max((float)($f['promised_sla_days'] ?? 22.0), 1.0);
        $handoff   = max((float)($f['carrier_handoff_days'] ?? 2.5), 0.0);
        $transit   = max((float)($f['actual_transit_days'] ?? 11.0), 0.5);

        $volume = $lengthCm * $heightCm * $widthCm;

        return [
            'Freight_to_Price_Ratio'  => round($freight / $price, 4),
            'Volume_cm3'              => round($volume, 1),
            'Volumetric_Weight_Ratio' => round($weightG / max($volume / 5.0, 1.0), 4),
            'Shipping_Speed_Pressure' => round($km / $slaDays, 2),
            'Carrier_Handoff_Ratio'   => round($handoff / $slaDays, 4),
            'SLA_Delay_Days'          => round($transit - $slaDays, 2),
            'Price_Per_Installment'   => round($payVal / $installments, 2),
        ];
    }

    public static function validateOrder(array $f): array
    {
        $errors = [];
        $bounds = [
            'price'                => [0.5, 50000],
            'freight_value'        => [0, 5000],
            'haversine_km'         => [0, 6000],
            'promised_sla_days'    => [1, 150],
            'actual_transit_days'  => [0.5, 200],
            'carrier_handoff_days' => [0, 100],
            'payment_installments' => [1, 36],
        ];

        foreach ($bounds as $key => [$min, $max]) {
            if (isset($f[$key]) && $f[$key] !== '') {
                if (!is_numeric($f[$key])) {
                    $errors[] = "{$key} must be numeric.";
                } else {
                    $val = (float)$f[$key];
                    if ($val < $min || $val > $max) {
                        $errors[] = "{$key} ({$val}) is outside valid bounds [{$min}, {$max}].";
                    }
                }
            }
        }
        return $errors;
    }

    public static function readCsv(string $filePath): array
    {
        if (!file_exists($filePath) || !is_readable($filePath)) {
            return [];
        }
        $rows = [];
        if (($handle = fopen($filePath, 'r')) !== false) {
            $headers = fgetcsv($handle);
            if ($headers !== false) {
                while (($data = fgetcsv($handle)) !== false) {
                    if (count($data) === count($headers)) {
                        $row = [];
                        foreach ($headers as $i => $col) {
                            $val = $data[$i];
                            $row[$col] = is_numeric($val) ? (float)$val : $val;
                        }
                        $rows[] = $row;
                    }
                }
            }
            fclose($handle);
        }
        return $rows;
    }

    public static function callMlService(string $baseUrl, string $path, string $method = 'GET', ?array $payload = null): array
    {
        $url = rtrim($baseUrl, '/') . '/' . ltrim($path, '/');

        if (function_exists('curl_init')) {
            $ch = curl_init($url);
            curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
            curl_setopt($ch, CURLOPT_TIMEOUT, 20);
            curl_setopt($ch, CURLOPT_CONNECTTIMEOUT, 5);
            curl_setopt($ch, CURLOPT_HTTPHEADER, ['Content-Type: application/json', 'Accept: application/json']);

            if (strtoupper($method) === 'POST') {
                curl_setopt($ch, CURLOPT_POST, true);
                curl_setopt($ch, CURLOPT_POSTFIELDS, json_encode($payload ?? []));
            }

            $body = curl_exec($ch);
            $status = (int)curl_getinfo($ch, CURLINFO_HTTP_CODE);
            $err = curl_error($ch);
            curl_close($ch);

            if ($body === false || $status === 0) {
                return ['ok' => false, 'status' => 502, 'error' => "ML service unreachable: {$err}"];
            }
            $decoded = json_decode($body, true);
            return [
                'ok' => $status >= 200 && $status < 300,
                'status' => $status,
                'data' => is_array($decoded) ? $decoded : ['raw' => $body],
            ];
        }

        return ['ok' => false, 'status' => 500, 'error' => 'cURL extension missing in PHP runtime.'];
    }
}
