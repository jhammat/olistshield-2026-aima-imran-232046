<?php
declare(strict_types=1);

/**
 * Automated PHP Unit & Dataset Test Suite for OlistShield 2026 (runs in backend-ci.yml).
 */

require_once __DIR__ . '/../src/LogisticsHelper.php';

$passed = 0;
$failed = 0;

function assertTrue(bool $cond, string $label): void
{
    global $passed, $failed;
    if ($cond) {
        echo "[PASS] {$label}\n";
        $passed++;
    } else {
        echo "[FAIL] {$label}\n";
        $failed++;
    }
}

$ratios = LogisticsHelper::computeSupplyChainRatios([
    'price' => 100.0, 'freight_value' => 35.0, 'payment_value' => 135.0, 'payment_installments' => 3,
    'product_weight_g' => 1000, 'product_length_cm' => 20, 'product_height_cm' => 10, 'product_width_cm' => 25,
    'haversine_km' => 1000, 'promised_sla_days' => 20, 'carrier_handoff_days' => 5, 'actual_transit_days' => 27,
]);
assertTrue(abs($ratios['Freight_to_Price_Ratio'] - 0.35) < 0.001, 'Freight-to-Price ratio (35/100 = 0.35)');
assertTrue(abs($ratios['SLA_Delay_Days'] - 7.0) < 0.01, 'SLA Delay calculation (27 - 20 = +7 days)');
assertTrue(abs($ratios['Carrier_Handoff_Ratio'] - 0.25) < 0.001, 'Carrier Handoff Ratio (5/20 = 0.25)');
assertTrue(abs($ratios['Shipping_Speed_Pressure'] - 50.0) < 0.01, 'Shipping Speed Pressure (1000/20 = 50 km/d)');

$ok = LogisticsHelper::validateOrder(['price' => 120, 'freight_value' => 18, 'haversine_km' => 450]);
assertTrue(count($ok) === 0, 'Valid order passes PHP clinical/logistics validation');

$bad = LogisticsHelper::validateOrder(['price' => -10, 'haversine_km' => 99999]);
assertTrue(count($bad) === 2, 'Out-of-bounds order rejected cleanly by PHP');

$csv = dirname(__DIR__, 2) . '/data/olist_2018_test_sample.csv';
$rows = LogisticsHelper::readCsv($csv);
assertTrue(count($rows) === 20, 'Olist 2018 test sample CSV loads 20 real future orders');

echo "\nPHP Test Summary: {$passed} passed, {$failed} failed.\n";
exit($failed > 0 ? 1 : 0);
