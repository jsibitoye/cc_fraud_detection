#!/bin/sh
set -eu

psql --quiet --set=ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    --set=reviewer_password="$REVIEWER_DB_PASSWORD" <<'SQL'
CREATE ROLE reviewer LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD :'reviewer_password';
ALTER DATABASE reviewer OWNER TO reviewer;
REVOKE CONNECT ON DATABASE reviewer FROM PUBLIC;
SQL
