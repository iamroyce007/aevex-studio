# AEVEX Studio editor (Next.js). The browser calls the API at NEXT_PUBLIC_AEVEX_API, fixed at build time.
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_AEVEX_API=http://localhost:8000
ENV NEXT_PUBLIC_AEVEX_API=$NEXT_PUBLIC_AEVEX_API
RUN npm run build

FROM node:22-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=build /app/package.json /app/package-lock.json ./
RUN npm ci --omit=dev
COPY --from=build /app/.next ./.next
COPY --from=build /app/public ./public
EXPOSE 3000
CMD ["npm", "start"]
