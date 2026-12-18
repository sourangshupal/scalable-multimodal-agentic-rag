-- Local development bootstrap only. Credentials here are non-secret local defaults.
-- The POSTGRES_USER (rag_migrator) is created by the postgres entrypoint as superuser/owner.
CREATE ROLE rag_app LOGIN PASSWORD 'rag_local_dev' NOSUPERUSER NOCREATEDB NOCREATEROLE;
GRANT CONNECT ON DATABASE rag TO rag_app;
GRANT USAGE ON SCHEMA public TO rag_app;
ALTER DEFAULT PRIVILEGES FOR ROLE rag_migrator IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app;
ALTER DEFAULT PRIVILEGES FOR ROLE rag_migrator IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO rag_app;
