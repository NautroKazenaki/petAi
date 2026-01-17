import { Module } from '@nestjs/common';
import { MlModule } from './ml/ml.module';
import { AppController } from './app.controller';
import { AppService } from './app.service';

@Module({
  imports: [MlModule],
  controllers: [AppController],
  providers: [AppService],
})
export class AppModule {}
