import { NestFactory } from '@nestjs/core';
import { AppModule } from './app.module';

async function bootstrap() {
  const app = await NestFactory.create(AppModule);
  
  // Enable CORS for Electron app
  app.enableCors({
    origin: ['http://localhost:5173', 'http://localhost:3000', 'http://127.0.0.1:5173'],
    credentials: true,
  });
  
  const port = process.env.PORT || 3001;
  await app.listen(port);
  
  console.log('='.repeat(50));
  console.log('License Plate Detection Backend');
  console.log('='.repeat(50));
  console.log(`Server running on: http://localhost:${port}`);
  console.log(`ML Service: http://localhost:8000`);
  console.log('='.repeat(50));
}

bootstrap();
