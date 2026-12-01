require("dotenv").config();

const http = require('http');
const fs = require('fs');
const path = require('path');
const session = require("express-session");
const bcrypt = require("bcrypt");
const { randomUUID } = require("crypto");

const hostname = '127.0.0.1';
const port = 3000;

const FLASK_HOST = '127.0.0.1';
const FLASK_PORT = 5000;

const USERS_FILE = path.join(__dirname, "data", "users.json");

if (
    !process.env.SESSION_SECRET ||
    !process.env.ADMIN_USERNAME ||
    !process.env.ADMIN_PASSWORD_HASH
) {
    throw new Error("Missing authentication settings in .env");
}

const sessionMiddleware = session({
    name: "admin.sid",
    secret: process.env.SESSION_SECRET,
    resave: false,
    saveUninitialized: false,
    cookie: {
        httpOnly: true,
        secure: process.env.NODE_ENV === "production",
        sameSite: "strict",
        maxAge: 30 * 60 * 1000
    }
});
// read users  
async function readUsers() {
    try {
        const data = await fs.promises.readFile(USERS_FILE, "utf8");
        return JSON.parse(data);
    } catch (err) {
        if (err.code === "ENOENT") return [];
        throw err;
    }
}

// Save users
async function saveUsers(users) {
    await fs.promises.mkdir(path.dirname(USERS_FILE), {
        recursive: true
    });

    await fs.promises.writeFile(
        USERS_FILE,
        JSON.stringify(users, null, 2)
    );
}

async function saveUsers(users) {
    await fs.promises.mkdir(path.dirname(USERS_FILE), {
        recursive: true
    });

    await fs.promises.writeFile(
        USERS_FILE,
        JSON.stringify(users, null, 2)
    );
}

// Read JSON request body
function readBody(req) {
    return new Promise((resolve, reject) => {
        let body = "";
        let size = 0;

        req.on("data", chunk => {
            size += chunk.length;

            if (size > 10000) {
                reject(new Error("Request body too large."));
                req.destroy();
                return;
            }

            body += chunk;
        });

        req.on("end", () => {
            try {
                resolve(JSON.parse(body || "{}"));
            } catch {
                reject(new Error("Invalid JSON."));
            }
        });

        req.on("error", reject);
    });
}

// Send JSON response
function sendJSON(res, status, data) {
    res.writeHead(status, {
        "Content-Type": "application/json",
        "Cache-Control": "no-store"
    });

    res.end(JSON.stringify(data));
}

// Check admin authentication
function requireAdmin(req, res) {
    if (req.session && req.session.isAdmin === true) {
        return true;
    }

    if (req.url.startsWith("/api/")) {
        sendJSON(res, 401, {
            error: "Please log in as an administrator."
        });
    } else {
        res.writeHead(302, {
            Location: "/login"
        });
        res.end();
    }

    return false;
}

async function handleRequest(req, res) {
    const url = new URL(req.url, `http://${hostname}:${port}`);
    const pathname = url.pathname;

    // Forward face scanner requests to Flask.
    if (pathname === '/health' || pathname === '/video_feed') {
        const proxyReq = http.request(
            {
                hostname: FLASK_HOST,
                port: FLASK_PORT,
                path: url.pathname + url.search,
                method: req.method,
                headers: {
                    accept: req.headers.accept || '*/*'
                }
            },
            (proxyRes) => {
                res.writeHead(proxyRes.statusCode || 502, {
                    'Content-Type':
                        proxyRes.headers['content-type'] ||
                        'application/json',
                    'Cache-Control': 'no-store'
                });

                // Forward video frames as they arrive.
                proxyRes.pipe(res);
            }
        );

        proxyReq.on('error', (err) => {
            console.error('Flask proxy error:', err.message);

            if (!res.headersSent) {
                res.writeHead(502, {
                    'Content-Type': 'application/json'
                });

                res.end(JSON.stringify({
                    ok: false,
                    error:
                        'Cannot connect to Flask. Make sure python app.py is running on port 5000.'
                }));
            } else {
                res.destroy();
            }
        });

        // Stop the upstream request if the browser disconnects.
        res.on('close', () => {
            if (!res.writableEnded) {
                proxyReq.destroy();
            }
        });

        proxyReq.end();
        return;
    }

    if (pathname === "/" && req.method === "GET") {
        return fs.readFile(
            path.join(__dirname, "public", "index.html"),
            (err, data) => {
                if (err) {
                    res.writeHead(500);
                    return res.end("Could not load homepage.");
                }

                res.writeHead(200, {
                    "Content-Type": "text/html; charset=utf-8"
                });

                res.end(data);
            }
        );
    }

    if (pathname === "/login" && req.method === "GET") {
        if (req.session.isAdmin) {
            res.writeHead(302, { Location: "/admin" });
            return res.end();
        }

        return fs.readFile(
            path.join(__dirname, "public", "login.html"),
            (err, data) => {
                if (err) {
                    res.writeHead(500);
                    return res.end("Could not load login page.");
                }

                res.writeHead(200, {
                    "Content-Type": "text/html; charset=utf-8",
                    "Cache-Control": "no-store"
                });

                res.end(data);
            }
        );
    }

    if (pathname === "/api/login" && req.method === "POST") {
        try {
            const { username, password } = await readBody(req);

            const passwordMatches = await bcrypt.compare(
                password,
                process.env.ADMIN_PASSWORD_HASH
            );

            if (
                typeof username !== "string" ||
                typeof password !== "string" ||
                username !== process.env.ADMIN_USERNAME ||
                !passwordMatches
            ) {
                return sendJSON(res, 401, {
                    error: "Invalid username or password."
                });
            }

            req.session.regenerate((err) => {
                if (err) {
                    console.error(err);

                    return sendJSON(res, 500, {
                        error: "Could not create login session."
                    });
                }

                req.session.isAdmin = true;

                req.session.save((saveErr) => {
                    if (saveErr) {
                        return sendJSON(res, 500, {
                            error: "Could not save login session."
                        });
                    }

                    sendJSON(res, 200, {
                        success: true
                    });
                });
            });

        } catch (err) {
            sendJSON(res, 400, {
                error: err.message || "Login failed."
            });
        }

        return;
    }

     if (pathname === "/api/logout" && req.method === "POST") {
        if (!requireAdmin(req, res)) return;

        return req.session.destroy((err) => {
            if (err) {
                return sendJSON(res, 500, {
                    error: "Could not log out."
                });
            }

            res.writeHead(200, {
                "Content-Type": "application/json",
                "Set-Cookie":
                    "admin.sid=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
            });

            res.end(JSON.stringify({
                success: true
            }));
        });
    }

    
    if (pathname === "/admin" && req.method === "GET") {
        if (!requireAdmin(req, res)) return;

        return fs.readFile(
            path.join(__dirname, "public", "users.html"),
            (err, data) => {
                if (err) {
                    res.writeHead(500);
                    return res.end("Could not load admin page.");
                }

                res.writeHead(200, {
                    "Content-Type": "text/html; charset=utf-8",
                    "Cache-Control": "no-store"
                });

                res.end(data);
            }
        );
    }

    // Old users URL always requires login
    if (pathname === "/users" && req.method === "GET") {
        res.writeHead(302, {
            Location: req.session.isAdmin ? "/admin" : "/login"
        });

        return res.end();
    }

    // ----------------------------------
    // PROTECTED USER API
    // ----------------------------------

    if (pathname === "/api/users" && req.method === "GET") {
        if (!requireAdmin(req, res)) return;

        try {
            return sendJSON(res, 200, await readUsers());
        } catch (err) {
            console.error(err);

            return sendJSON(res, 500, {
                error: "Could not load users."
            });
        }
    }

    if (pathname === "/api/users" && req.method === "POST") {
        if (!requireAdmin(req, res)) return;

        try {
            const { name, role = "" } = await readBody(req);

            if (
                typeof name !== "string" ||
                !name.trim() ||
                typeof role !== "string"
            ) {
                return sendJSON(res, 400, {
                    error: "Please provide a valid name and role."
                });
            }

            const users = await readUsers();

            const newUser = {
                id: randomUUID(),
                name: name.trim(),
                role: role.trim()
            };

            users.push(newUser);

            await saveUsers(users);

            return sendJSON(res, 201, newUser);

        } catch (err) {
            console.error(err);

            return sendJSON(res, 400, {
                error: err.message || "Could not add user."
            });
        }
    }

    const deleteMatch = pathname.match(/^\/api\/users\/([^/]+)$/);

    if (deleteMatch && req.method === "DELETE") {
        if (!requireAdmin(req, res)) return;

        try {
            const users = await readUsers();

            const updatedUsers = users.filter(
                user => user.id !== decodeURIComponent(deleteMatch[1])
            );

            if (updatedUsers.length === users.length) {
                return sendJSON(res, 404, {
                    error: "User not found."
                });
            }

            await saveUsers(updatedUsers);

            res.writeHead(204);
            return res.end();

        } catch (err) {
            console.error(err);

            return sendJSON(res, 500, {
                error: "Could not remove user."
            });
        }
    }

    // Serve the existing HTML pages.
    let filePath;
    let contentType = 'text/html; charset=utf-8';

    switch (pathname) {
        case '/custom.css':
            filePath = path.join(__dirname, 'public', 'custom.css');
            contentType = 'text/css; charset=utf-8';
            break;

        case '/point-cloud.js':
            filePath = path.join(__dirname, 'public', 'point-cloud.js');
            contentType = 'text/javascript; charset=utf-8';
            break;

        default:
            res.statusCode = 404;
            res.setHeader('Content-Type', 'text/plain; charset=utf-8');
            res.end('404 - Page not found');
            return;
    }

    fs.readFile(filePath, (err, data) => {
        if (err) {
            console.error('File read error:', err.message);
            res.statusCode = 500;
            res.end('Could not load the requested page.');
            return;
        }

        res.statusCode = 200;
        res.setHeader('Content-Type', contentType);
        res.end(data);
    });
}

const server = http.createServer((req, res) => {

    sessionMiddleware(req, res, () => {
        handleRequest(req, res).catch((err) => {
            console.error("Server error:", err);

            if (!res.headersSent) {
                sendJSON(res, 500, {
                    error: "Internal server error."
                });
            } else {
                res.destroy();
            }
        });
    });

});

server.listen(port, hostname, () => {
    console.log(`Node.js server running at http://${hostname}:${port}`);
});