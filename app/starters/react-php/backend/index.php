<?php
declare(strict_types=1);

// Every request under /api/ runs this file from the top. db/schema.sql makes the database the first time.
$db = new PDO('sqlite:desk.db');
$db->setAttribute(PDO::ATTR_ERRMODE, PDO::ERRMODE_EXCEPTION);
$db->setAttribute(PDO::ATTR_DEFAULT_FETCH_MODE, PDO::FETCH_ASSOC);

$method = $_SERVER['REQUEST_METHOD'];
$path = parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH);
$input = json_decode(file_get_contents('php://input') ?: '{}', true) ?? [];

if ($path === '/api/jobs' && $method === 'GET') {
    list_jobs($db, trim($_GET['q'] ?? ''));
}
if ($path === '/api/jobs' && $method === 'POST') {
    add_job($db, $input);
}
if (preg_match('#^/api/jobs/(\d+)$#', $path, $match)) {
    if ($method === 'PATCH') {
        set_status($db, (int) $match[1], (string) ($input['status'] ?? ''));
    }
    if ($method === 'DELETE') {
        $db->prepare('DELETE FROM jobs WHERE id = ?')->execute([(int) $match[1]]);
        answer(['ok' => true]);
    }
}
answer(['error' => "There is nothing at $method $path."], 404);

/** Send the answer as JSON, and end the request. */
function answer(array $data, int $status = 200): never
{
    http_response_code($status);
    header('Content-Type: application/json');
    echo json_encode($data);
    exit;
}

function list_jobs(PDO $db, string $words): never
{
    $jobs = $db->prepare("
        SELECT jobs.id, customers.name AS customer, item, price, status, created_at
        FROM jobs JOIN customers ON customers.id = jobs.customer_id
        WHERE item LIKE :words ESCAPE '!' OR customers.name LIKE :words ESCAPE '!'
        ORDER BY status = 'done', jobs.id DESC");
    // (% and _ in the search are looked for as they are)
    $jobs->execute([':words' => '%' . strtr($words, ['!' => '!!', '%' => '!%', '_' => '!_']) . '%']);
    answer(['jobs' => $jobs->fetchAll()]);
}

function add_job(PDO $db, array $input): never
{
    $customer = trim((string) ($input['customer'] ?? ''));
    $item = trim((string) ($input['item'] ?? ''));
    $price = $input['price'] ?? '';
    if ($customer === '' || $item === '') {
        answer(['error' => 'Enter the customer and the item.'], 422);
    }
    if (!is_numeric($price) || $price < 0) {
        answer(['error' => 'Enter a price of 0 or more.'], 422);
    }

    // The customer and the job are saved together, or neither is.
    $db->beginTransaction();
    $db->prepare('INSERT INTO customers (name) VALUES (?) ON CONFLICT (name) DO NOTHING')->execute([$customer]);
    $db->prepare('
        INSERT INTO jobs (customer_id, item, price, created_at)
        SELECT id, ?, ?, ? FROM customers WHERE name = ?')->execute([$item, (float) $price, gmdate('Y-m-d\TH:i:s\Z'), $customer]);
    $id = (int) $db->lastInsertId();
    $db->commit();
    answer(['id' => $id], 201);
}

function set_status(PDO $db, int $id, string $status): never
{
    if (!in_array($status, ['waiting', 'working', 'done'], true)) {
        answer(['error' => 'A job is waiting, working or done.'], 422);
    }
    $change = $db->prepare('UPDATE jobs SET status = ? WHERE id = ?');
    $change->execute([$status, $id]);
    if ($change->rowCount() === 0) {
        answer(['error' => 'That job is gone.'], 404);
    }
    answer(['ok' => true]);
}
